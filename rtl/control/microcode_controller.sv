// Microcode Controller
// Fetches 128-bit instructions from SRAM and dispatches to engines
// Serial by default; explicit disjoint GEMM + DMA LOAD prefetch pair

`timescale 1ns/1ps

module microcode_controller #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter ADDR_WIDTH = 16,
    parameter MAX_SEQ_LEN = 16,
    parameter WORD_BYTES = 8
)(
    input  logic                      clk,
    input  logic                      rst_n,
    
    // Control interface
    input  logic                      start,
    input  logic                      fault,
    output logic                      busy,
    output logic                      done,
    input  logic [ADDR_WIDTH-1:0]     ucode_base_addr,
    input  logic [15:0]               ucode_length,
    
    // SRAM interface for instruction fetch
    output logic [ADDR_WIDTH-1:0]     sram_rd_addr,
    input  logic [127:0]              sram_rd_data,
    input  logic                      sram_rd_valid,
    output logic                      sram_rd_en,
    
    // Engine command interfaces
    // GEMM
    output logic                      gemm_start,
    input  logic                      gemm_busy,
    output logic [15:0]               gemm_dim_m,
    output logic [15:0]               gemm_dim_k,
    output logic [15:0]               gemm_dim_n,
    output logic                      gemm_transpose_b,
    output logic                      gemm_accumulate,
    output logic [2:0]                gemm_select,
    output logic                      gemm_requant,
    output logic [15:0]               gemm_imm,
    output logic [31:0]               gemm_token_base,
    output logic                      gemm_score_export,
    output logic [15:0]               gemm_src_a,
    output logic [15:0]               gemm_src_b,
    output logic [15:0]               gemm_dst,
    
    // Softmax
    output logic                      softmax_start,
    input  logic                      softmax_busy,
    output logic [15:0]               softmax_m,
    output logic [15:0]               softmax_n,
    output logic                      softmax_causal,
    output logic                      softmax_precision,
    output logic [7:0]                softmax_frac,
    output logic [15:0]               softmax_visible,
    output logic [15:0]               softmax_src, softmax_dst,
    
    // LayerNorm
    output logic                      layernorm_start,
    output logic [2:0]                layernorm_format,
    output logic                      layernorm_rms16,
    output logic [15:0]               layernorm_frac16,
    input  logic                      layernorm_busy,
    output logic [15:0]               layernorm_dim, layernorm_rows,
    output logic [15:0]               layernorm_src, layernorm_dst, layernorm_gamma, layernorm_beta,
    
    // GELU
    output logic                      gelu_start,
    output logic                      gelu_high_precision,
    output logic                      silu_mode,
    input  logic                      gelu_busy,
    output logic [15:0]               gelu_count,
    output logic [15:0]               gelu_src, gelu_dst,
    
    // Vector
    output logic                      vec_start,
    input  logic                      vec_busy,
    output logic [2:0]                vec_op,
    output logic [2:0]                vec_precision_op,
    output logic [7:0]                vec_precision_frac_a,
    output logic [2:0]                vec_combine_select,
    output logic                      vec_mul_q4,
    output logic [15:0]               vec_count,
    output logic [15:0]               vec_rows, vec_src_stride,
    output logic [15:0]               vec_imm,
    output logic [15:0]               vec_src_a,
    output logic [15:0]               vec_src_b,
    output logic [15:0]               vec_dst,
    
    // DMA
    output logic                      dma_start,
    input  logic                      dma_busy,
    output logic                      dma_direction,
    output logic [31:0]               dma_byte_count,
    output logic [31:0]               dma_ddr_addr,
    output logic [15:0]               dma_sram_addr,
    
    // Barrier sync
    output logic                      barrier_wait,
    input  logic                      all_engines_idle
);

    // Instruction format (128 bits)
    typedef struct packed {
        logic [15:0] imm;
        logic [15:0] k;
        logic [15:0] n;
        logic [15:0] m;
        logic [15:0] src1;
        logic [15:0] src0;
        logic [15:0] dst;
        logic [7:0]  flags;
        logic [7:0]  opcode;
    } instruction_t;
    
    // Opcodes
    localparam OPCODE_NOP       = 8'h00;
    localparam OPCODE_DMA_LOAD  = 8'h01;
    localparam OPCODE_DMA_STORE = 8'h02;
    localparam OPCODE_GEMM      = 8'h03;
    localparam OPCODE_VEC       = 8'h04; // Used for various ops based on flags? No, VEC opcode covers add/mul etc?
                                         // ARCHITECTURE.md defines VEC_ADD=0x07 etc as separate opcodes?
                                         // "3.2 Opcodes" table lists VEC_ADD, VEC_MUL separately.
                                         // But here I defined OPCODE_VEC = 0x04.
                                         // Let's stick to the implementation here and use sub-opcodes or distinct opcodes.
                                         // The implementation of vec_engine takes `operation` input.
                                         // I should map instruction opcodes to engine ops.
    localparam OPCODE_SOFTMAX   = 8'h05;
    localparam OPCODE_LAYERNORM = 8'h06;
    localparam OPCODE_GELU      = 8'h07;
    // ARCHITECTURE.md had separate opcodes. Let's align.
    localparam OPCODE_VEC_ADD   = 8'h08;
    localparam OPCODE_VEC_MUL   = 8'h09;
    localparam OPCODE_VEC_COPY  = 8'h0A;
    localparam OPCODE_VEC_COPY2D = 8'h0B;
    localparam OPCODE_VEC_COMBINE = 8'h0C;
    localparam OPCODE_RMS16 = 8'h0D;
    localparam OPCODE_ADD16 = 8'h0E;
    localparam OPCODE_MUL16 = 8'h0F;
    localparam OPCODE_SILU16 = 8'h10;
    localparam OPCODE_SWIGLU16 = 8'h11;
    localparam OPCODE_COMBINE_SELECT = 8'h12;
    localparam OPCODE_SOFTMAX16 = 8'h13;
    localparam OPCODE_UNPACK12 = 8'h14;
    
    localparam OPCODE_BARRIER   = 8'hFE;
    localparam OPCODE_END       = 8'hFF;
    
    // Engine IDs
    localparam ENGINE_GEMM      = 3'd0;
    localparam ENGINE_SOFTMAX   = 3'd1;
    localparam ENGINE_LAYERNORM = 3'd2;
    localparam ENGINE_GELU      = 3'd3;
    localparam ENGINE_VEC       = 3'd4;
    localparam ENGINE_DMA       = 3'd5;
    localparam NUM_ENGINES      = 6;
    
    // States
    typedef enum logic [2:0] {
        IDLE,
        FETCH,
        DECODE,
        DISPATCH,
        WAIT_BARRIER,
        DONE_STATE
    } state_t;
    
    state_t state, next_state;
    
    // Program counter
    logic [15:0] pc;
    logic [15:0] ucode_end;
    logic [ADDR_WIDTH-1:0] base_latched;
    
    // Current instruction
    instruction_t current_instr;
    logic instr_valid;
    
    // Scoreboard
    logic [NUM_ENGINES-1:0] scoreboard;
    logic [NUM_ENGINES-1:0] scoreboard_set;
    logic [NUM_ENGINES-1:0] scoreboard_clear;
    
    logic [NUM_ENGINES-1:0] engine_busy;
    assign engine_busy = {dma_busy, vec_busy, gelu_busy, layernorm_busy, softmax_busy, gemm_busy};
    
    // Decode target engine
    logic [2:0] target_engine;
    always_comb begin
        case (current_instr.opcode)
            OPCODE_GEMM:      target_engine = ENGINE_GEMM;
            OPCODE_SOFTMAX, OPCODE_SOFTMAX16:   target_engine = ENGINE_SOFTMAX;
            OPCODE_LAYERNORM, OPCODE_RMS16: target_engine = ENGINE_LAYERNORM;
            OPCODE_GELU:      target_engine = ENGINE_GELU;
            OPCODE_VEC, OPCODE_VEC_ADD, OPCODE_VEC_MUL, OPCODE_VEC_COPY, OPCODE_VEC_COPY2D, OPCODE_VEC_COMBINE, OPCODE_ADD16, OPCODE_MUL16, OPCODE_SILU16, OPCODE_SWIGLU16, OPCODE_COMBINE_SELECT, OPCODE_UNPACK12:
                              target_engine = ENGINE_VEC;
            OPCODE_DMA_LOAD,
            OPCODE_DMA_STORE: target_engine = ENGINE_DMA;
            default:          target_engine = 3'd7;
        endcase
    end
    
    // Explicit opt-in: GEMM flag bit 6 permits fetching its next
    // instruction before completion. A following DMA LOAD with flag bit
    // 0 may issue early only when all SRAM regions are disjoint at WORD
    // granularity (including microcode). Every other engine stays serial.
    // The scoreboard includes registered starts, not just busy, so no
    // launch-window fetch or completion race is introduced.
    logic gemm_prefetch_enabled;
    logic serial_ready, lone_gemm, fetch_ready, dispatch_ready;
    logic [33:0] a_bytes,b_bytes,c_bytes,code_bytes,load_bytes;
    logic valid_gemm_ranges, can_fetch_early, can_prefetch;

    function automatic logic in_sram(input logic [15:0] addr, input logic [33:0] count);
        in_sram = 34'(addr)+count <= 34'd65536;
    endfunction
    function automatic logic disjoint_words(
        input logic [15:0] a, input logic [33:0] an,
        input logic [15:0] b, input logic [33:0] bn
    );
        // Compare half-open word intervals. A physical word read/write
        // collision is forbidden even when the byte lanes do not overlap.
        disjoint_words = an==0 || bn==0 ||
            ((34'(a)+an+34'(WORD_BYTES-1))>>$clog2(WORD_BYTES)) <= (34'(b)>>$clog2(WORD_BYTES)) ||
            ((34'(b)+bn+34'(WORD_BYTES-1))>>$clog2(WORD_BYTES)) <= (34'(a)>>$clog2(WORD_BYTES));
    endfunction

    assign a_bytes = 34'(gemm_dim_m)*34'(gemm_dim_k);
    assign b_bytes = 34'(gemm_dim_n)*34'(gemm_dim_k);
    assign c_bytes = (gemm_select[0] && gemm_dim_m==1 && !gemm_requant && !gemm_accumulate)
                     ? (gemm_score_export ? 34'd8 : 34'd4) : (34'(gemm_dim_m)*34'(gemm_dim_n) << (gemm_requant ? 0 : 2));
    assign code_bytes = 34'(ucode_end)<<4;
    assign load_bytes = 34'(current_instr.m);
    assign valid_gemm_ranges = in_sram(gemm_src_a,a_bytes) && in_sram(gemm_src_b,b_bytes) &&
                               in_sram(gemm_dst,c_bytes) && in_sram(16'(base_latched),code_bytes);
    assign serial_ready = !fault && all_engines_idle && scoreboard=='0 && scoreboard_set=='0;
    assign lone_gemm = !fault && gemm_busy && !dma_busy && !softmax_busy &&
                       !layernorm_busy && !gelu_busy && !vec_busy &&
                       scoreboard==6'b000001 && scoreboard_set=='0;
    assign can_fetch_early = lone_gemm && gemm_prefetch_enabled && valid_gemm_ranges &&
                             disjoint_words(gemm_dst,c_bytes,16'(base_latched),code_bytes);
    assign can_prefetch = can_fetch_early && current_instr.opcode==OPCODE_DMA_LOAD &&
                          current_instr.flags[0] && load_bytes!=0 &&
                          in_sram(current_instr.dst,load_bytes) &&
                          disjoint_words(current_instr.dst,load_bytes,gemm_src_a,a_bytes) &&
                          disjoint_words(current_instr.dst,load_bytes,gemm_src_b,b_bytes) &&
                          disjoint_words(current_instr.dst,load_bytes,gemm_dst,c_bytes) &&
                          disjoint_words(current_instr.dst,load_bytes,16'(base_latched),code_bytes);
    assign fetch_ready = serial_ready || can_fetch_early;
    assign dispatch_ready = serial_ready || can_prefetch;

    // Scoreboard logic
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) scoreboard <= '0;
        else scoreboard <= (scoreboard | scoreboard_set) & ~scoreboard_clear;
    end
    
    always_comb scoreboard_clear = ~engine_busy & scoreboard;
    
    // Sequential logic
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            pc <= '0;
            sram_rd_addr <= '0;
            sram_rd_en <= 1'b0;
            ucode_end <= '0;
            base_latched <= '0;
            current_instr <= '0;
            instr_valid <= 1'b0;
            gemm_prefetch_enabled <= 1'b0;
            scoreboard_set <= '0;
            gemm_start <= 1'b0;
            softmax_start <= 1'b0;
            layernorm_start <= 1'b0;
            gelu_start <= 1'b0;
            vec_start <= 1'b0;
            dma_start <= 1'b0;
            barrier_wait <= 1'b0;
            
            // Output registers reset
            gemm_dim_m <= '0; gemm_dim_k <= '0; gemm_dim_n <= '0;
            gemm_transpose_b <= '0; gemm_accumulate <= '0; gemm_requant <= '0; gemm_select <= '0; gemm_imm <= '0; gemm_token_base <= '0; gemm_score_export <= 1'b0;
            gemm_src_a <= '0; gemm_src_b <= '0; gemm_dst <= '0;
            softmax_m <= '0; softmax_n <= '0; softmax_causal <= '0; softmax_precision<=0; softmax_frac<='0; softmax_visible<='0;
            softmax_src <= '0; softmax_dst <= '0;
            layernorm_dim <= '0; layernorm_rows <= '0; layernorm_format <= '0; layernorm_rms16 <= 1'b0; layernorm_frac16 <= '0;
            layernorm_src <= '0; layernorm_dst <= '0; layernorm_gamma <= '0; layernorm_beta <= '0;
            gelu_count <= '0; gelu_high_precision <= 1'b0; silu_mode <= 1'b0;
            gelu_src <= '0; gelu_dst <= '0;
            vec_op <= '0; vec_precision_op <= '0; vec_precision_frac_a <= '0; vec_combine_select <= '0; vec_mul_q4 <= 1'b0; vec_count <= '0; vec_imm <= '0;
            vec_rows <= '0; vec_src_stride <= '0;
            vec_src_a <= '0; vec_src_b <= '0; vec_dst <= '0;
            dma_direction <= '0; dma_byte_count <= '0;
            dma_ddr_addr <= '0; dma_sram_addr <= '0;
        end else begin
            sram_rd_en <= 1'b0;
            // Default: no starts
            gemm_start <= 1'b0;
            softmax_start <= 1'b0;
            layernorm_start <= 1'b0;
            gelu_start <= 1'b0;
            vec_start <= 1'b0;
            dma_start <= 1'b0;
            scoreboard_set <= '0;
            barrier_wait <= 1'b0;
            
            state <= next_state;
            
            case (state)
                IDLE: begin
                    pc <= '0;
                    instr_valid <= 1'b0;
                    gemm_prefetch_enabled <= 1'b0;
                    if (start) begin
                        ucode_end <= ucode_length;
                        base_latched <= ucode_base_addr;
                    end
                end
                
                FETCH: begin
                    // pc counts 128-bit instructions; SRAM addresses bytes.
                    if (fetch_ready && pc < ucode_end) begin
                        sram_rd_addr <= base_latched + (ADDR_WIDTH'(pc) << 4);
                        sram_rd_en <= 1'b1;
                    end else begin
                        sram_rd_en <= 1'b0;
                    end
                end
                
                DECODE: begin
                    if (sram_rd_valid) begin
                        current_instr <= instruction_t'(sram_rd_data);
                        instr_valid <= !fault;
                    end
                end
                
                DISPATCH: begin
                    if (instr_valid && !fault) begin
                        // A window permits only the immediate next op.
                        // A dependent/ordinary op waits for both engines.
                        gemm_prefetch_enabled <= 1'b0;
                        case (current_instr.opcode)
                            OPCODE_NOP: begin
                                pc <= pc + 1;
                                instr_valid <= 1'b0;
                            end
                            
                            OPCODE_GEMM: begin
                                if (dispatch_ready) begin
                                    gemm_start <= 1'b1;
                                    gemm_prefetch_enabled <= current_instr.flags[6];
                                    // Extended raw-selection mode: flag7 plus SELECT.
                                    // Encode global token_base[31:16] in M, [15:0] in IMM;
                                    // the physical GEMM remains a single activation row.
                                    if(current_instr.flags[7] && current_instr.flags[3] &&
                                       !current_instr.flags[1] && !current_instr.flags[2]) begin
                                        gemm_dim_m <= 16'd1;
                                        gemm_token_base <= {current_instr.m,current_instr.imm};
                                        gemm_score_export <= 1'b1;
                                    end else begin
                                        gemm_dim_m <= current_instr.m;
                                        gemm_token_base <= {16'd0,current_instr.imm};
                                        gemm_score_export <= 1'b0;
                                    end
                                    gemm_dim_k <= current_instr.k;
                                    gemm_dim_n <= current_instr.n;
                                    gemm_transpose_b <= current_instr.flags[0];
                                    gemm_requant <= current_instr.flags[1];
                                    gemm_accumulate <= current_instr.flags[2];
                                    gemm_select <= current_instr.flags[5:3];
                                    gemm_imm <= current_instr.imm;
                                    gemm_src_a <= current_instr.src0;
                                    gemm_src_b <= current_instr.src1;
                                    gemm_dst <= current_instr.dst;
                                    scoreboard_set[ENGINE_GEMM] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_SOFTMAX, OPCODE_SOFTMAX16: begin
                                if (dispatch_ready) begin
                                    softmax_start <= 1'b1;
                                    softmax_m <= current_instr.m;
                                    softmax_n <= current_instr.n;
                                    softmax_causal <= current_instr.opcode==OPCODE_SOFTMAX16 ? current_instr.imm[0] : current_instr.flags[0];
                                    softmax_precision<=current_instr.opcode==OPCODE_SOFTMAX16;
                                    softmax_frac<=current_instr.flags; softmax_visible<=current_instr.k;
                                    softmax_src <= current_instr.src0; softmax_dst <= current_instr.dst;
                                    scoreboard_set[ENGINE_SOFTMAX] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_LAYERNORM, OPCODE_RMS16: begin
                                if (dispatch_ready) begin
                                    layernorm_start <= 1'b1;
                                    layernorm_dim <= current_instr.n;
                                    layernorm_format <= current_instr.flags[2:0];
                                    layernorm_rms16 <= current_instr.opcode == OPCODE_RMS16;
                                    layernorm_frac16 <= {current_instr.flags,current_instr.k[7:0]};
                                    layernorm_rows <= current_instr.m;
                                    layernorm_src <= current_instr.src0; layernorm_dst <= current_instr.dst;
                                    layernorm_gamma <= current_instr.src1; layernorm_beta <= current_instr.imm;
                                    scoreboard_set[ENGINE_LAYERNORM] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_GELU: begin
                                if (dispatch_ready) begin
                                    gelu_start <= 1'b1;
                                    gelu_count <= current_instr.n;
                                    gelu_high_precision <= current_instr.flags[0];
                                    silu_mode <= current_instr.flags[1];
                                    gelu_src <= current_instr.src0;
                                    gelu_dst <= current_instr.dst;
                                    scoreboard_set[ENGINE_GELU] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_VEC, OPCODE_VEC_ADD, OPCODE_VEC_MUL, OPCODE_VEC_COPY, OPCODE_VEC_COPY2D, OPCODE_VEC_COMBINE, OPCODE_ADD16, OPCODE_MUL16, OPCODE_SILU16, OPCODE_SWIGLU16, OPCODE_COMBINE_SELECT, OPCODE_UNPACK12: begin
                                if (dispatch_ready) begin
                                    vec_start <= 1'b1;
                                    vec_count <= current_instr.n;
                                    vec_rows <= current_instr.m;
                                    vec_src_stride <= current_instr.k;
                                    vec_imm <= current_instr.imm;
                                    vec_src_a <= current_instr.src0;
                                    vec_src_b <= current_instr.src1;
                                    vec_dst <= current_instr.dst;
                                    // Precision modes are separate from the original byte opcodes.
                                    vec_precision_frac_a <= current_instr.flags;
                                    vec_combine_select <= current_instr.opcode == OPCODE_COMBINE_SELECT ? {1'b1,current_instr.flags[5:4]} : 3'b000;
                                    case (current_instr.opcode)
                                        OPCODE_ADD16: vec_precision_op <= 3'd1;
                                        OPCODE_MUL16: vec_precision_op <= 3'd2;
                                        OPCODE_SILU16: vec_precision_op <= 3'd3;
                                        OPCODE_SWIGLU16: vec_precision_op <= 3'd4;
                                        OPCODE_UNPACK12: vec_precision_op <= 3'd5;
                                        default: vec_precision_op <= '0;
                                    endcase
                                    // Map opcode to vec engine op
                                    vec_mul_q4 <= (current_instr.opcode == OPCODE_VEC_MUL || current_instr.opcode == OPCODE_VEC_COMBINE) && current_instr.flags[0];
                                    case (current_instr.opcode)
                                        OPCODE_VEC_ADD: vec_op <= 3'b001; // ADD
                                        OPCODE_VEC_MUL: vec_op <= 3'b010; // MUL
                                        OPCODE_VEC_COPY: vec_op <= 3'b110; // COPY
                                        OPCODE_VEC_COMBINE, OPCODE_COMBINE_SELECT: vec_op <= 3'b100; // balanced-byte partial combine
                                        OPCODE_VEC_COPY2D: vec_op <= 3'b111; // COPY2D
                                        default: vec_op <= 3'b000;
                                    endcase
                                    scoreboard_set[ENGINE_VEC] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_DMA_LOAD: begin
                                if (dispatch_ready) begin
                                    dma_start <= 1'b1;
                                    dma_direction <= 1'b0; // DDR -> SRAM
                                    dma_byte_count <= {16'd0, current_instr.m};
                                    dma_ddr_addr <= {current_instr.imm, current_instr.src0};
                                    dma_sram_addr <= current_instr.dst;
                                    scoreboard_set[ENGINE_DMA] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_DMA_STORE: begin
                                if (dispatch_ready) begin
                                    dma_start <= 1'b1;
                                    dma_direction <= 1'b1; // SRAM -> DDR
                                    dma_byte_count <= {16'd0, current_instr.m};
                                    dma_ddr_addr <= {current_instr.imm, current_instr.dst};
                                    dma_sram_addr <= current_instr.src0;
                                    scoreboard_set[ENGINE_DMA] <= 1'b1;
                                    pc <= pc + 1;
                                    instr_valid <= 1'b0;
                                end
                            end
                            
                            OPCODE_BARRIER: begin
                                barrier_wait <= 1'b1;
                            end
                            
                            OPCODE_END: begin
                                // Program complete
                            end

                            default: begin
                                pc <= pc + 1;
                                instr_valid <= 1'b0;
                            end
                        endcase
                    end
                end
                
                WAIT_BARRIER: begin
                    barrier_wait <= 1'b1;
                    if (all_engines_idle) begin
                        pc <= pc + 1;
                        instr_valid <= 1'b0;
                    end
                end
                
                DONE_STATE: begin
                    // Done
                end

                default: begin
                    // no-op
                end
            endcase
        end
    end
    
    // Next state logic
    always_comb begin
        next_state = state;
        
        case (state)
            IDLE: if (start) next_state = FETCH;
            FETCH: begin
                if (pc < ucode_end && fetch_ready) next_state = DECODE;
                else if (pc >= ucode_end && serial_ready) next_state = DONE_STATE;
            end
            DECODE: if (sram_rd_valid) next_state = DISPATCH;
            DISPATCH: begin
                if (instr_valid && !fault) begin
                    case (current_instr.opcode)
                        OPCODE_END: if (all_engines_idle) next_state = DONE_STATE;
                        OPCODE_BARRIER: next_state = WAIT_BARRIER;
                        default: begin
                            // NOP/unknown opcodes have no scoreboard entry.
                            if (target_engine >= NUM_ENGINES) next_state = FETCH;
                            else if (dispatch_ready) next_state = FETCH;
                        end
                    endcase
                end
            end
            WAIT_BARRIER: if (all_engines_idle) next_state = FETCH;
            DONE_STATE: next_state = IDLE;
            default: next_state = IDLE;
        endcase
        // A DMA response fault stops instruction issue, after the faulty
        // engine has drained its outstanding transfer.
        if (fault && state != IDLE && state != DONE_STATE && all_engines_idle &&
            (state != DECODE || sram_rd_valid))
            next_state = DONE_STATE;
    end
    
    assign busy = (state != IDLE);
    assign done = (state == DONE_STATE);

endmodule
