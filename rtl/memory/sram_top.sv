// Dual-Port SRAM for NPU
// Two independent banks: SRAM0 (64KB main) and SRAM1 (8KB auxiliary)

`timescale 1ns/1ps

module sram_bank #(
    parameter DATA_WIDTH = 8,
    parameter ADDR_WIDTH = 16,
    parameter SIZE = 65536,  // 64KB default
    parameter INIT_FILE = ""
)(
    input  logic                      clk,
    
    // Port A (read/write)
    input  logic [ADDR_WIDTH-1:0]     addr_a,
    input  logic [DATA_WIDTH-1:0]     wdata_a,
    output logic [DATA_WIDTH-1:0]     rdata_a,
    input  logic                      we_a,      // Write enable
    input  logic                      re_a,      // Read enable
    
    // Port B (read only)
    input  logic [ADDR_WIDTH-1:0]     addr_b,
    output logic [DATA_WIDTH-1:0]     rdata_b,
    input  logic                      re_b
);

    localparam int INDEX_WIDTH = $clog2(SIZE);

    // Memory array
    logic [DATA_WIDTH-1:0] mem [0:SIZE-1] /* verilator public_flat_rd */;
    
    initial begin
        if (INIT_FILE != "") begin
            $readmemh(INIT_FILE, mem);
        end
    end
    
    // Port A operation
    always_ff @(posedge clk) begin
        if (we_a) begin
            mem[addr_a[INDEX_WIDTH-1:0]] <= wdata_a;
        end
        if (re_a) begin
            rdata_a <= mem[addr_a[INDEX_WIDTH-1:0]];
        end
    end
    
    // Port B operation (read only)
    always_ff @(posedge clk) begin
        if (re_b) begin
            rdata_b <= mem[addr_b[INDEX_WIDTH-1:0]];
        end
    end

endmodule


// Main SRAM uses 64/128/256-bit words with byte enables. Byte addresses
// and synchronous read latency are unchanged. Each port reads one word;
// its registered byte lane selects the legacy engine result.
module sram_word_bank #(
    parameter INIT_FILE = "",
    parameter WORD_BYTES = 8
)(
    input logic clk,
    input logic [15:0] addr_a, addr_b,
    input logic [WORD_BYTES*8-1:0] wdata_a,
    input logic [WORD_BYTES-1:0] wstrb_a,
    input logic re_a, re_b,
    output logic [7:0] rdata_a, rdata_b,
    output logic [WORD_BYTES*8-1:0] word_a,word_b
);
    localparam int LANE_BITS=$clog2(WORD_BYTES);
    logic [WORD_BYTES*8-1:0] mem [0:65536/WORD_BYTES-1] /* verilator public_flat_rd */;
    logic [LANE_BITS-1:0] lane_a, lane_b;
    initial if (INIT_FILE != "") $readmemh(INIT_FILE, mem);

    always_ff @(posedge clk) begin
        for (int i=0; i<WORD_BYTES; i++) begin
            if (wstrb_a[i]) mem[addr_a[15:LANE_BITS]][8*i+:8] <= wdata_a[8*i+:8];
        end
        if (re_a) begin
            word_a <= mem[addr_a[15:LANE_BITS]];
            lane_a <= addr_a[LANE_BITS-1:0];
        end
        if (re_b) begin
            word_b <= mem[addr_b[15:LANE_BITS]];
            lane_b <= addr_b[LANE_BITS-1:0];
        end
    end
    assign rdata_a = word_a[8*lane_a+:8];
    assign rdata_b = word_b[8*lane_b+:8];
endmodule

// SRAM Top Level - Both banks with arbitration
module sram_top #(
    parameter DATA_WIDTH = 8,
    parameter SRAM0_INIT_FILE = "sram0_init.hex",
    parameter SRAM1_INIT_FILE = "sram1_init.hex",
    parameter WORD_BYTES = 8
)(
    input  logic                      clk,
    input  logic                      rst_n,
    // Engine interfaces (request-based)
    // Each engine can request read/write access
    
    // GEMM engine
    input  logic [15:0]               gemm_rd_addr,
    output logic [DATA_WIDTH-1:0]     gemm_rd_data,
    output logic [WORD_BYTES*8-1:0]               gemm_rd_word,
    input  logic                      gemm_rd_en,
    input  logic [15:0]               gemm_wr_addr,
    input  logic [DATA_WIDTH-1:0]     gemm_wr_data,
    input  logic                      gemm_wr_en,
    
    // Softmax engine
    input  logic [15:0]               softmax_rd_addr,
    output logic [DATA_WIDTH-1:0]     softmax_rd_data,
    input  logic                      softmax_rd_en,
    input  logic [15:0]               softmax_wr_addr,
    input  logic [DATA_WIDTH-1:0]     softmax_wr_data,
    input  logic                      softmax_wr_en,
    
    // LayerNorm engine
    input  logic [15:0]               layernorm_rd_addr,
    output logic [DATA_WIDTH-1:0]     layernorm_rd_data,
    input  logic                      layernorm_rd_en,
    input  logic [15:0]               layernorm_wr_addr,
    input  logic [DATA_WIDTH-1:0]     layernorm_wr_data,
    input  logic                      layernorm_wr_en,
    input  logic [15:0]               layernorm_rd_addr_b,  // For beta/gamma
    output logic [DATA_WIDTH-1:0]     layernorm_rd_data_b,
    input  logic                      layernorm_rd_en_b,
    
    // GELU engine
    input  logic [15:0]               gelu_rd_addr,
    output logic [DATA_WIDTH-1:0]     gelu_rd_data,
    input  logic                      gelu_rd_en,
    input  logic [15:0]               gelu_wr_addr,
    input  logic [DATA_WIDTH-1:0]     gelu_wr_data,
    input  logic                      gelu_wr_en,
    
    // Vector engine
    input  logic [15:0]               vec_rd_addr,
    output logic [DATA_WIDTH-1:0]     vec_rd_data,
    input  logic                      vec_rd_en,
    input  logic [15:0]               vec_rd_addr_b,  // For binary ops
    output logic [DATA_WIDTH-1:0]     vec_rd_data_b,
    input  logic                      vec_rd_en_b,
    input  logic [15:0]               vec_wr_addr,
    input  logic [DATA_WIDTH-1:0]     vec_wr_data,
    input  logic                      vec_wr_en,
    input logic vec_wr_word_en,
    input logic [WORD_BYTES*8-1:0] vec_wr_word,
    output logic [WORD_BYTES*8-1:0] vec_rd_word_a,vec_rd_word_b,
    
    // DMA engine
    input  logic [15:0]               dma_rd_addr,
    output logic [DATA_WIDTH-1:0]     dma_rd_data,
    input  logic                      dma_rd_en,
    input  logic [15:0]               dma_wr_addr,
    input  logic [WORD_BYTES*8-1:0]              dma_wr_data,
    input  logic [WORD_BYTES-1:0]  dma_wr_strb,
    input  logic                      dma_wr_en,
    
    // Microcode storage (read only by controller)
    input  logic [15:0]               ucode_rd_addr,
    output logic [127:0]              ucode_rd_data,  // 128-bit instructions
    input  logic                      ucode_rd_en,
    output logic                      ucode_rd_valid,
    output logic                      ucode_port_request
);

    localparam int LANE_BITS=$clog2(WORD_BYTES);
    // Priority arbiter
    // SRAM0 (64KB) - Main workspace
    // Port A: GEMM writes have priority over DMA LOAD commits (DMA
    // holds its beat until granted by the top). Other engines stay serial.
    // Port B: GEMM reads have priority over instruction fetch; fetch
    // waits before sampling a word. LN/vector second operands stay serial.
    
    // SRAM0 Port A signals
    logic [15:0] sram0_addr_a;
    logic [7:0] sram0_wdata_a;
    logic [7:0] sram0_rdata_a;
    logic sram0_we_a;
    logic sram0_re_a;
    logic [WORD_BYTES*8-1:0] sram0_word_wdata;
    logic [WORD_BYTES-1:0] sram0_wstrb;
    assign sram0_word_wdata = dma_wr_en ? dma_wr_data :
                             vec_wr_word_en ? vec_wr_word : {WORD_BYTES{sram0_wdata_a}}; // Only the selected byte strobe writes.
    assign sram0_wstrb = dma_wr_en ? dma_wr_strb :
                         vec_wr_word_en ? {WORD_BYTES{1'b1}} : (sram0_we_a ? (WORD_BYTES'(1) << sram0_addr_a[LANE_BITS-1:0]) : '0);
    
    // Port B assembles an instruction from the accepted physical SRAM words.
    // A 256-bit word can contain two aligned 128-bit instructions.
    // A GEMM request can delay a READ, never an accepted capture.
    // Streaming GEMV explicitly yields when code fetch is waiting.
    typedef enum logic [1:0] {UC_IDLE, UC_READ, UC_CAPTURE, UC_ASSEMBLE} uc_state_t;
    uc_state_t uc_state;
    logic [15:0] uc_base;
    logic [3:0] uc_index;
    logic [15:0] uc_byte_addr;
    logic [4:0] uc_count;
    logic [LANE_BITS:0] uc_lane_count;
    logic [4:0] uc_remaining;
    logic uc_byte_en;
    logic uc_byte_grant;
    logic [WORD_BYTES*8-1:0] uc_word;
    assign uc_byte_addr = uc_base + 16'(uc_index);
    assign uc_byte_en = (uc_state == UC_READ);
    assign ucode_port_request = uc_byte_en;
    assign uc_lane_count = (LANE_BITS+1)'(WORD_BYTES) - (LANE_BITS+1)'(uc_byte_addr[LANE_BITS-1:0]);
    assign uc_remaining = 5'd16 - {1'b0,uc_index};
    assign uc_count = int'(uc_remaining) < int'(uc_lane_count) ? uc_remaining : 5'(uc_lane_count);
    assign uc_byte_grant = uc_byte_en && !gemm_rd_en;

    // Logic for SRAM0 Muxing
    always_comb begin
        sram0_addr_a = '0;
        sram0_wdata_a = '0;
        sram0_we_a = 0;
        sram0_re_a = 0;
        
        // DMA write enable represents an accepted commit, not a held request.
        if (dma_wr_en) begin
            sram0_addr_a = dma_wr_addr;
            sram0_wdata_a = '0;
            sram0_we_a = 1;
        end else if (dma_rd_en) begin
            sram0_addr_a = dma_rd_addr;
            sram0_re_a = 1;
        end else if (gemm_wr_en) begin
            sram0_addr_a = gemm_wr_addr;
            sram0_wdata_a = gemm_wr_data;
            sram0_we_a = 1;
        end else if (softmax_wr_en) begin
            sram0_addr_a = softmax_wr_addr;
            sram0_wdata_a = softmax_wr_data;
            sram0_we_a = 1;
        end else if (softmax_rd_en) begin
            sram0_addr_a = softmax_rd_addr;
            sram0_re_a = 1;
        end else if (layernorm_wr_en) begin
            sram0_addr_a = layernorm_wr_addr;
            sram0_wdata_a = layernorm_wr_data;
            sram0_we_a = 1;
        end else if (layernorm_rd_en) begin
            sram0_addr_a = layernorm_rd_addr;
            sram0_re_a = 1;
        end else if (gelu_wr_en) begin
            sram0_addr_a = gelu_wr_addr;
            sram0_wdata_a = gelu_wr_data;
            sram0_we_a = 1;
        end else if (gelu_rd_en) begin
            sram0_addr_a = gelu_rd_addr;
            sram0_re_a = 1;
        end else if (vec_wr_en) begin
            sram0_addr_a = vec_wr_addr;
            sram0_wdata_a = vec_wr_data;
            sram0_we_a = 1;
        end else if (vec_rd_en) begin
            sram0_addr_a = vec_rd_addr;
            sram0_re_a = 1;
        end
    end
    
    // Read data distribution
    assign dma_rd_data = sram0_rdata_a; // Registered read data remains valid after request
    assign gemm_rd_data = sram0_rdata_b; // SRAM read data is consumed one cycle later

    assign softmax_rd_data = sram0_rdata_a;
    assign layernorm_rd_data = sram0_rdata_a;
    assign layernorm_rd_data_b = sram0_rdata_b;
    assign gelu_rd_data = sram0_rdata_a;
    // Read data is registered in the SRAM, so keep it visible after
    // the one-cycle request is deasserted (the adapter consumes it next cycle).
    assign vec_rd_data = sram0_rdata_a;
    
    logic [DATA_WIDTH-1:0] sram0_rdata_b;
    assign vec_rd_data_b = sram0_rdata_b;
    assign vec_rd_word_b=gemm_rd_word;
    logic [DATA_WIDTH-1:0] sram1_rdata_a_unused;
    logic [DATA_WIDTH-1:0] sram1_rdata_b_unused;

    // Instantiate SRAM0
    sram_word_bank #(
        .INIT_FILE(SRAM0_INIT_FILE), .WORD_BYTES(WORD_BYTES)
    ) sram0 (
        .clk(clk),
        .addr_a(sram0_addr_a),
        .wdata_a(sram0_word_wdata),
        .rdata_a(sram0_rdata_a),
        .word_a(vec_rd_word_a),.word_b(gemm_rd_word),
        .wstrb_a(sram0_wstrb),
        .re_a(sram0_re_a),
        
        .addr_b(gemm_rd_en ? gemm_rd_addr : (uc_byte_en ? uc_byte_addr :
                (layernorm_rd_en_b ? layernorm_rd_addr_b : vec_rd_addr_b))),
        .rdata_b(sram0_rdata_b),
        .re_b(gemm_rd_en || uc_byte_grant || layernorm_rd_en_b || vec_rd_en_b)
    );
    
    // The memory samples the address at READ. Capture all bytes in the
    // accepted word within this instruction at the following edge; byte
    // zero is always the opcode, including for an unaligned base.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            uc_state <= UC_IDLE;
            uc_base <= '0;
            uc_index <= '0;
            ucode_rd_data <= '0;
            uc_word <= '0;
            ucode_rd_valid <= 1'b0;
        end else begin
            ucode_rd_valid <= 1'b0;
            case (uc_state)
                UC_IDLE: if (ucode_rd_en) begin
                    uc_base <= ucode_rd_addr;
                    uc_index <= '0;
                    uc_state <= UC_READ;
                end
                UC_READ: if (uc_byte_grant) uc_state <= UC_CAPTURE;
                UC_CAPTURE: begin
                    // Capture the accepted word before the byte alignment
                    // and instruction assembly muxes. GEMM can use port B
                    // again while this private word is assembled.
                    uc_word <= gemm_rd_word;
                    uc_state <= UC_ASSEMBLE;
                end
                UC_ASSEMBLE: begin
                    for (int i=0; i<WORD_BYTES && i<16; i++) begin
                        if (i<int'(uc_count))
                            ucode_rd_data[8*(int'(uc_index)+i) +: 8] <=
                                uc_word[8*(int'(uc_byte_addr[LANE_BITS-1:0])+i) +: 8];
                    end
                    if (6'(uc_index)+6'(uc_count)>=6'd16) begin
                        ucode_rd_valid <= 1'b1;
                        uc_state <= UC_IDLE;
                    end else begin
                        uc_index <= uc_index + 4'(uc_count);
                        uc_state <= UC_READ;
                    end
                end
                default: uc_state <= UC_IDLE;
            endcase
        end
    end

    // Keep currently-unused placeholder/control inputs explicit for lint hygiene
    logic unused_sram_inputs;
    assign unused_sram_inputs = &{
        1'b0,
        sram1_rdata_a_unused,
        sram1_rdata_b_unused
    };

    // SRAM1 (Aux) - Placeholder logic
    sram_bank #(
        .DATA_WIDTH(DATA_WIDTH),
        .ADDR_WIDTH(16),
        .SIZE(8192),
        .INIT_FILE(SRAM1_INIT_FILE)
    ) sram1 (
        .clk(clk),
        .addr_a('0), .wdata_a('0), .rdata_a(sram1_rdata_a_unused), .we_a(0), .re_a(0),
        .addr_b('0), .rdata_b(sram1_rdata_b_unused), .re_b(0)
    );

endmodule
