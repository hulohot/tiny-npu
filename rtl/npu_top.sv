// Tiny NPU Top-Level Module
// Integrates Microcode Controller, SRAM, DMA, and Compute Engines

`timescale 1ns/1ps

module npu_top #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter ARRAY_SIZE = 16,
    parameter SRAM0_SIZE = 65536,  // 64KB
    parameter SRAM1_SIZE = 8192,    // 8KB
    parameter WORD_BYTES = 8,      // 8, 16 or 32
    parameter CHUNKED_GEMV_MAX_K = 4864 // set <=64 to disable chunked streaming
)(
    input  logic        clk,
    input  logic        rst_n,
    
    // AXI4-Lite control interface
    input  logic [31:0] s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [31:0] s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,
    
    // AXI4 DDR interface
    output logic [31:0] m_axi_araddr,
    output logic [7:0]  m_axi_arlen,
    output logic [2:0]  m_axi_arsize,
    output logic [1:0]  m_axi_arburst,
    output logic        m_axi_arvalid,
    input  logic        m_axi_arready,
    input  logic [WORD_BYTES*8-1:0] m_axi_rdata,
    input  logic [1:0]  m_axi_rresp,
    input  logic        m_axi_rlast,
    input  logic        m_axi_rvalid,
    output logic        m_axi_rready,
    output logic [31:0] m_axi_awaddr,
    output logic [7:0]  m_axi_awlen,
    output logic [2:0]  m_axi_awsize,
    output logic [1:0]  m_axi_awburst,
    output logic        m_axi_awvalid,
    input  logic        m_axi_awready,
    output logic [WORD_BYTES*8-1:0] m_axi_wdata,
    output logic [WORD_BYTES-1:0] m_axi_wstrb,
    output logic        m_axi_wlast,
    output logic        m_axi_wvalid,
    input  logic        m_axi_wready,
    input  logic [1:0]  m_axi_bresp,
    input  logic        m_axi_bvalid,
    output logic        m_axi_bready,
    
    // Status
    output logic        busy,
    output logic        done
);

    // Internal signals
    
    // Control registers
    logic [31:0] ctrl_reg;
    logic [31:0] status_reg;
    logic [31:0] ucode_base_reg;
    logic [31:0] ucode_len_reg;
    logic [31:0] ddr_base_wgt_reg;
    logic [31:0] exec_mode_reg;
    
    // Start/Busy signals
    logic start_pulse;
    logic controller_busy;
    logic controller_done;
    
    // Engine control signals
    logic gemm_start, gemm_busy, gemm_done;
    logic softmax_start, softmax_busy, softmax_done;
    logic layernorm_start, layernorm_busy, layernorm_done;
    logic gelu_start, gelu_busy, gelu_done, gelu_high_precision, silu_mode;
    logic [2:0] layernorm_format;
    logic layernorm_rms16;
    logic [15:0] layernorm_frac16;
    logic vec_start, vec_busy, vec_done;
    logic dma_start, dma_busy, dma_done;
    logic dma_error, dma_fault;
    
    // Engine configuration signals
    logic [15:0] gemm_dim_m, gemm_dim_k, gemm_dim_n;
    logic gemm_transpose_b, gemm_accumulate, gemm_requant;
    logic [15:0] gemm_imm;
    logic [31:0] gemm_token_base;
    logic gemm_score_export;
    logic [2:0] gemm_select;
    logic [15:0] gemm_src_a, gemm_src_b, gemm_dst;
    
    logic softmax_causal,softmax_precision;
    logic [7:0] softmax_frac;
    logic [15:0] softmax_visible;
    logic [15:0] softmax_m, softmax_n, softmax_src, softmax_dst;
    
    logic [15:0] layernorm_dim, layernorm_rows, layernorm_src, layernorm_dst, layernorm_gamma, layernorm_beta;
    logic [15:0] gelu_count, gelu_src, gelu_dst;
    
    logic [2:0] vec_op,vec_precision_op,vec_combine_select;
    logic [7:0] vec_precision_frac_a;
    logic vec_mul_q4;
    logic [15:0] vec_count;
    logic [15:0] vec_rows, vec_src_stride;
    logic [15:0] vec_imm;
    logic [15:0] vec_src_a, vec_src_b, vec_dst;
    
    logic dma_direction;
    logic [31:0] dma_byte_count;
    logic [31:0] dma_ddr_addr;
    logic [15:0] dma_sram_addr;
    
    // SRAM interfaces
    // GEMM
    logic [15:0] gemm_rd_addr /* verilator public_flat_rd */;
    logic [DATA_WIDTH-1:0] gemm_rd_data;
    logic [WORD_BYTES*8-1:0] gemm_rd_word;
    logic gemm_rd_en /* verilator public_flat_rd */;
    logic [15:0] gemm_wr_addr /* verilator public_flat_rd */;
    logic [DATA_WIDTH-1:0] gemm_wr_data;
    logic gemm_wr_en;
    
    // Softmax
    logic [15:0] softmax_rd_addr;
    logic [DATA_WIDTH-1:0] softmax_rd_data;
    logic softmax_rd_en;
    logic [15:0] softmax_wr_addr;
    logic [DATA_WIDTH-1:0] softmax_wr_data;
    logic softmax_wr_en;
    
    // LayerNorm
    logic [15:0] layernorm_rd_addr;
    logic [DATA_WIDTH-1:0] layernorm_rd_data;
    logic layernorm_rd_en;
    logic [15:0] layernorm_wr_addr;
    logic [DATA_WIDTH-1:0] layernorm_wr_data;
    logic layernorm_wr_en;
    logic [15:0] layernorm_rd_addr_b;
    logic [DATA_WIDTH-1:0] layernorm_rd_data_b;
    logic layernorm_rd_en_b;
    
    // GELU
    logic [15:0] gelu_rd_addr;
    logic [DATA_WIDTH-1:0] gelu_rd_data;
    logic gelu_rd_en;
    logic [15:0] gelu_wr_addr;
    logic [DATA_WIDTH-1:0] gelu_wr_data;
    logic gelu_wr_en;
    
    // Vector
    logic [15:0] vec_rd_addr;
    logic [DATA_WIDTH-1:0] vec_rd_data;
    logic vec_rd_en;
    logic [15:0] vec_rd_addr_b;
    logic [DATA_WIDTH-1:0] vec_rd_data_b;
    logic vec_rd_en_b;
    logic [15:0] vec_wr_addr;
    logic [DATA_WIDTH-1:0] vec_wr_data;
    logic vec_wr_en,vec_wr_word_en;
    logic [WORD_BYTES*8-1:0] vec_wr_word,vec_rd_word_a,vec_rd_word_b;
    
    // DMA
    logic [15:0] dma_rd_addr;
    logic [DATA_WIDTH-1:0] dma_rd_data;
    logic dma_rd_en /* verilator public_flat_rd */;
    logic [15:0] dma_wr_addr /* verilator public_flat_rd */;
    logic [WORD_BYTES*8-1:0] dma_wr_data;
    logic [WORD_BYTES-1:0] dma_wr_strb /* verilator public_flat_rd */;
    logic dma_wr_en /* verilator public_flat_rd */;
    logic dma_wr_request /* verilator public_flat_rd */;
    logic dma_write_ready;
    // GEMM never stalls; DMA holds a masked write until accepted.
    assign dma_write_ready = !gemm_wr_en;
    assign dma_wr_en = dma_wr_request && dma_write_ready;
    
    // Microcode
    logic [15:0] ucode_rd_addr;
    logic [127:0] ucode_rd_data;
    logic ucode_rd_en, ucode_rd_valid, ucode_port_request;

    // Explicit sinks for intentionally-unconsumed outputs
    logic barrier_wait_unused;
    logic gemm_array_load_weights_unused;
    logic [$clog2(ARRAY_SIZE)-1:0] gemm_array_weight_row_unused;
    logic [DATA_WIDTH-1:0] gemm_array_weight_in_unused [0:ARRAY_SIZE-1];
    logic unused_top_wiring;

    // Tie-offs for currently unimplemented engine SRAM ports to avoid dead/undriven wiring
    assign dma_wr_addr       = dma_rd_addr;

    // Register file instance
    npu_regs regs (
        .clk(clk),
        .rst_n(rst_n),
        .s_axi_awaddr(s_axi_awaddr),
        .s_axi_awvalid(s_axi_awvalid),
        .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata),
        .s_axi_wstrb(s_axi_wstrb),
        .s_axi_wvalid(s_axi_wvalid),
        .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp),
        .s_axi_bvalid(s_axi_bvalid),
        .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr),
        .s_axi_arvalid(s_axi_arvalid),
        .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata),
        .s_axi_rresp(s_axi_rresp),
        .s_axi_rvalid(s_axi_rvalid),
        .s_axi_rready(s_axi_rready),
        .ctrl_reg(ctrl_reg),
        .status_reg(status_reg),
        .ucode_base_reg(ucode_base_reg),
        .ucode_len_reg(ucode_len_reg),
        .ddr_base_wgt_reg(ddr_base_wgt_reg),
        .exec_mode_reg(exec_mode_reg),
        .busy(controller_busy),
        .done(controller_done),
        .fault(dma_fault)
    );
    
    // Start pulse generation
    logic start_r;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) start_r <= 1'b0;
        else start_r <= ctrl_reg[0];
    end
    assign start_pulse = ctrl_reg[0] && !start_r && !busy;

    // Sticky program status, cleared by the next program launch.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) dma_fault <= 1'b0;
        else if (start_pulse) dma_fault <= 1'b0;
        else if (dma_error) dma_fault <= 1'b1;
    end
    
    assign busy = controller_busy;
    assign done = controller_done;
    
    // ========================================================================
    // Microcode Controller
    // ========================================================================
    microcode_controller #(.DATA_WIDTH(DATA_WIDTH), .WORD_BYTES(WORD_BYTES)) controller (
        .clk(clk),
        .rst_n(rst_n),
        .start(start_pulse),
        .fault(dma_fault),
        .busy(controller_busy),
        .done(controller_done),
        .ucode_base_addr(ucode_base_reg[15:0]),
        .ucode_length(ucode_len_reg[15:0]),
        .sram_rd_addr(ucode_rd_addr),
        .sram_rd_data(ucode_rd_data),
        .sram_rd_valid(ucode_rd_valid),
        .sram_rd_en(ucode_rd_en),
        
        .gemm_start(gemm_start),
        .gemm_busy(gemm_busy),
        .gemm_dim_m(gemm_dim_m),
        .gemm_dim_k(gemm_dim_k),
        .gemm_dim_n(gemm_dim_n),
        .gemm_transpose_b(gemm_transpose_b),
        .gemm_accumulate(gemm_accumulate),
        .gemm_select(gemm_select),
        .gemm_requant(gemm_requant),
        .gemm_imm(gemm_imm), .gemm_token_base(gemm_token_base), .gemm_score_export(gemm_score_export),
        .gemm_src_a(gemm_src_a), .gemm_src_b(gemm_src_b), .gemm_dst(gemm_dst),
        
        .softmax_start(softmax_start),
        .softmax_busy(softmax_busy),
        .softmax_m(softmax_m),
        .softmax_n(softmax_n),
        .softmax_causal(softmax_causal),
        .softmax_precision(softmax_precision),.softmax_frac(softmax_frac),.softmax_visible(softmax_visible),
        .softmax_src(softmax_src), .softmax_dst(softmax_dst),
        
        .layernorm_start(layernorm_start), .layernorm_format(layernorm_format),
        .layernorm_rms16(layernorm_rms16), .layernorm_frac16(layernorm_frac16),
        .layernorm_busy(layernorm_busy),
        .layernorm_dim(layernorm_dim), .layernorm_rows(layernorm_rows),
        .layernorm_src(layernorm_src), .layernorm_dst(layernorm_dst),
        .layernorm_gamma(layernorm_gamma), .layernorm_beta(layernorm_beta),
        
        .gelu_start(gelu_start), .gelu_high_precision(gelu_high_precision), .silu_mode(silu_mode),
        .gelu_busy(gelu_busy),
        .gelu_count(gelu_count),
        .gelu_src(gelu_src), .gelu_dst(gelu_dst),
        
        .vec_start(vec_start),
        .vec_busy(vec_busy),
        .vec_op(vec_op), .vec_mul_q4(vec_mul_q4),
        .vec_precision_op(vec_precision_op), .vec_precision_frac_a(vec_precision_frac_a),
        .vec_combine_select(vec_combine_select),
        .vec_count(vec_count),
        .vec_rows(vec_rows), .vec_src_stride(vec_src_stride),
        .vec_imm(vec_imm),
        .vec_src_a(vec_src_a),
        .vec_src_b(vec_src_b),
        .vec_dst(vec_dst),
        
        .dma_start(dma_start),
        .dma_busy(dma_busy),
        .dma_direction(dma_direction),
        .dma_byte_count(dma_byte_count),
        .dma_ddr_addr(dma_ddr_addr),
        .dma_sram_addr(dma_sram_addr),
        
        .barrier_wait(barrier_wait_unused),
        .all_engines_idle(!gemm_busy && !softmax_busy && !layernorm_busy && 
                          !gelu_busy && !vec_busy && !dma_busy)
    );
    
    // ========================================================================
    // SRAM Top
    // ========================================================================
    sram_top #(.DATA_WIDTH(DATA_WIDTH), .WORD_BYTES(WORD_BYTES)) sram (
        .clk(clk),
        .rst_n(rst_n),
        .gemm_rd_addr(gemm_rd_addr),
        .gemm_rd_data(gemm_rd_data),
        .gemm_rd_word(gemm_rd_word),
        .gemm_rd_en(gemm_rd_en),
        .gemm_wr_addr(gemm_wr_addr),
        .gemm_wr_data(gemm_wr_data),
        .gemm_wr_en(gemm_wr_en),
        .softmax_rd_addr(softmax_rd_addr),
        .softmax_rd_data(softmax_rd_data),
        .softmax_rd_en(softmax_rd_en),
        .softmax_wr_addr(softmax_wr_addr), .softmax_wr_data(softmax_wr_data), .softmax_wr_en(softmax_wr_en),
        .layernorm_rd_addr(layernorm_rd_addr),
        .layernorm_rd_data(layernorm_rd_data),
        .layernorm_rd_en(layernorm_rd_en),
        .layernorm_wr_addr(layernorm_wr_addr),
        .layernorm_wr_data(layernorm_wr_data),
        .layernorm_wr_en(layernorm_wr_en),
        .layernorm_rd_addr_b(layernorm_rd_addr_b),
        .layernorm_rd_data_b(layernorm_rd_data_b),
        .layernorm_rd_en_b(layernorm_rd_en_b),
        .gelu_rd_addr(gelu_rd_addr),
        .gelu_rd_data(gelu_rd_data),
        .gelu_rd_en(gelu_rd_en),
        .gelu_wr_addr(gelu_wr_addr),
        .gelu_wr_data(gelu_wr_data),
        .gelu_wr_en(gelu_wr_en),
        .vec_rd_addr(vec_rd_addr),
        .vec_rd_data(vec_rd_data),
        .vec_rd_en(vec_rd_en),
        .vec_rd_addr_b(vec_rd_addr_b),
        .vec_rd_data_b(vec_rd_data_b),
        .vec_rd_en_b(vec_rd_en_b),
        .vec_wr_addr(vec_wr_addr),
        .vec_wr_data(vec_wr_data),
        .vec_wr_en(vec_wr_en),
        .vec_wr_word_en(vec_wr_word_en),.vec_wr_word(vec_wr_word),
        .vec_rd_word_a(vec_rd_word_a),.vec_rd_word_b(vec_rd_word_b),
        .dma_rd_addr(dma_rd_addr),
        .dma_rd_data(dma_rd_data),
        .dma_rd_en(dma_rd_en),
        .dma_wr_addr(dma_wr_addr),
        .dma_wr_data(dma_wr_data),
        .dma_wr_strb(dma_wr_strb),
        .dma_wr_en(dma_wr_en),
        .ucode_rd_addr(ucode_rd_addr),
        .ucode_rd_data(ucode_rd_data),
        .ucode_rd_en(ucode_rd_en),
        .ucode_rd_valid(ucode_rd_valid),
        .ucode_port_request(ucode_port_request)
    );
    
    // ========================================================================
    // Engines
    // ========================================================================
    
    gemm_engine #(.DATA_WIDTH(DATA_WIDTH), .WORD_BYTES(WORD_BYTES), .CHUNKED_GEMV_MAX_K(CHUNKED_GEMV_MAX_K)) gemm (
        .clk(clk),
        .rst_n(rst_n),
        .start(gemm_start),
        .busy(gemm_busy),
        .done(gemm_done),
        .src_a_addr(gemm_src_a),
        .src_b_addr(gemm_src_b),
        .dst_addr(gemm_dst),
        .dim_m(gemm_dim_m),
        .dim_k(gemm_dim_k),
        .dim_n(gemm_dim_n),
        .transpose_b(gemm_transpose_b),
        .accumulate(gemm_accumulate),
        .select_token(gemm_select[0]),
        .select_first(gemm_select[1]),
        .select_last(gemm_select[2]),
        .token_base(gemm_token_base), .select_score(gemm_score_export),
        .scale(gemm_imm[15:8]),
        .shift(gemm_imm[7:0]),
        .requant_en(gemm_requant),
        .sram_rd_addr(gemm_rd_addr),
        .sram_rd_data(gemm_rd_data),
        .sram_rd_word(gemm_rd_word),
        .ucode_port_request(ucode_port_request),
        .sram_rd_en(gemm_rd_en),
        .sram_wr_addr(gemm_wr_addr),
        .sram_wr_data(gemm_wr_data),
        .sram_wr_en(gemm_wr_en),
        .array_load_weights(gemm_array_load_weights_unused),
        .array_weight_row(gemm_array_weight_row_unused),
        .array_weight_in(gemm_array_weight_in_unused)
    );
    
    dma_engine #(.DATA_WIDTH(DATA_WIDTH), .WORD_BYTES(WORD_BYTES)) dma (
        .clk(clk),
        .rst_n(rst_n),
        .start(dma_start),
        .busy(dma_busy),
        .done(dma_done),
        .error(dma_error),
        .direction(dma_direction),
        .ddr_addr(dma_ddr_addr),
        .sram_addr(dma_sram_addr),
        .byte_count(dma_byte_count),
        .m_axi_araddr(m_axi_araddr),
        .m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst),
        .m_axi_arvalid(m_axi_arvalid),
        .m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata),
        .m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid),
        .m_axi_rready(m_axi_rready),
        .m_axi_awaddr(m_axi_awaddr),
        .m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize),
        .m_axi_awburst(m_axi_awburst),
        .m_axi_awvalid(m_axi_awvalid),
        .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata),
        .m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast),
        .m_axi_wvalid(m_axi_wvalid),
        .m_axi_wready(m_axi_wready),
        .m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid),
        .m_axi_bready(m_axi_bready),
        .sram_addr_out(dma_rd_addr), // Shared rd/wr port
        .sram_wdata(dma_wr_data),
        .sram_wstrb(dma_wr_strb),
        .sram_we(dma_wr_request),
        .sram_write_ready(dma_write_ready),
        .sram_re(dma_rd_en),
        .sram_rdata(dma_rd_data)
    );
    
    vec_mem_engine #(.DATA_WIDTH(DATA_WIDTH),.WORD_BYTES(WORD_BYTES)) vec (
        .clk(clk), .rst_n(rst_n),
        .start(vec_start), .busy(vec_busy), .done(vec_done),
        .operation(vec_op), .mul_q4(vec_mul_q4), .num_elements(vec_count),
        .precision_op(vec_precision_op), .precision_frac_a(vec_precision_frac_a),
        .combine_select(vec_combine_select),
        .immediate(vec_imm[DATA_WIDTH-1:0]),
        .num_rows(vec_rows), .src_stride(vec_src_stride), .dst_stride(vec_imm),
        .src_a_addr(vec_src_a), .src_b_addr(vec_src_b), .dst_addr(vec_dst),
        .rd_addr(vec_rd_addr), .rd_data(vec_rd_data), .rd_en(vec_rd_en),
        .rd_addr_b(vec_rd_addr_b), .rd_data_b(vec_rd_data_b), .rd_en_b(vec_rd_en_b),
        .wr_addr(vec_wr_addr), .wr_data(vec_wr_data), .wr_en(vec_wr_en),
        .rd_word_a(vec_rd_word_a),.rd_word_b(vec_rd_word_b),.wr_word(vec_wr_word),.wr_word_en(vec_wr_word_en)
    );

    gelu_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) gelu (
        .clk(clk), .rst_n(rst_n), .start(gelu_start), .high_precision(gelu_high_precision), .silu_mode(silu_mode),
        .busy(gelu_busy), .done(gelu_done), .num_elements(gelu_count),
        .src_addr(gelu_src), .dst_addr(gelu_dst),
        .rd_addr(gelu_rd_addr), .rd_data(gelu_rd_data), .rd_en(gelu_rd_en),
        .wr_addr(gelu_wr_addr), .wr_data(gelu_wr_data), .wr_en(gelu_wr_en)
    );

    layernorm_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) layernorm (
        .clk(clk), .rst_n(rst_n), .start(layernorm_start), .input_format(layernorm_format),
        .precision_mode(layernorm_rms16), .precision_fracs(layernorm_frac16),
        .busy(layernorm_busy), .done(layernorm_done),
        .rows(layernorm_rows), .dim(layernorm_dim), .src_addr(layernorm_src),
        .dst_addr(layernorm_dst), .gamma_addr(layernorm_gamma), .beta_addr(layernorm_beta),
        .rd_addr(layernorm_rd_addr), .rd_data(layernorm_rd_data), .rd_en(layernorm_rd_en),
        .rd_addr_b(layernorm_rd_addr_b), .rd_data_b(layernorm_rd_data_b), .rd_en_b(layernorm_rd_en_b),
        .wr_addr(layernorm_wr_addr), .wr_data(layernorm_wr_data), .wr_en(layernorm_wr_en)
    );

    softmax_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) softmax (
        .clk(clk),.rst_n(rst_n),.start(softmax_start),.busy(softmax_busy),.done(softmax_done),
        .rows(softmax_m),.cols(softmax_n),.causal(softmax_causal),
        .precision_mode(softmax_precision),.precision_frac(softmax_frac),.visible_prefix(softmax_visible),
        .src_addr(softmax_src),.dst_addr(softmax_dst),
        .rd_addr(softmax_rd_addr),.rd_data(softmax_rd_data),.rd_en(softmax_rd_en),
        .wr_addr(softmax_wr_addr),.wr_data(softmax_wr_data),.wr_en(softmax_wr_en)
    );

    // Aggregate intentionally-unused signals to keep top-level wiring lint-clean
    assign unused_top_wiring = &{
        1'b0,
        status_reg[31:1],
        ddr_base_wgt_reg,
        exec_mode_reg,
        gemm_done,
        softmax_done,
        layernorm_done,
        gelu_done,
        vec_done,
        dma_done,
        vec_imm,
        barrier_wait_unused,
        gemm_array_load_weights_unused,
        gemm_array_weight_row_unused,
        gemm_array_weight_in_unused
    };
    
endmodule

// Register module implementation
module npu_regs (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] s_axi_awaddr,
    input  logic        s_axi_awvalid,
    output logic        s_axi_awready,
    input  logic [31:0] s_axi_wdata,
    input  logic [3:0]  s_axi_wstrb,
    input  logic        s_axi_wvalid,
    output logic        s_axi_wready,
    output logic [1:0]  s_axi_bresp,
    output logic        s_axi_bvalid,
    input  logic        s_axi_bready,
    input  logic [31:0] s_axi_araddr,
    input  logic        s_axi_arvalid,
    output logic        s_axi_arready,
    output logic [31:0] s_axi_rdata,
    output logic [1:0]  s_axi_rresp,
    output logic        s_axi_rvalid,
    input  logic        s_axi_rready,
    output logic [31:0] ctrl_reg,
    output logic [31:0] status_reg,
    output logic [31:0] ucode_base_reg,
    output logic [31:0] ucode_len_reg,
    output logic [31:0] ddr_base_wgt_reg,
    output logic [31:0] exec_mode_reg,
    input  logic        busy,
    input  logic        done,
    input  logic        fault
);
    // One outstanding write and read, independently. AXI-Lite AW and W
    // can arrive in either order; a response is issued only after both.
    logic [31:0] regs [0:15];
    logic aw_pending, w_pending;
    logic [3:0] aw_index, w_strb;
    logic [31:0] w_data;

    assign s_axi_awready = rst_n && !aw_pending && !s_axi_bvalid;
    assign s_axi_wready  = rst_n && !w_pending && !s_axi_bvalid;
    assign s_axi_arready = rst_n && !s_axi_rvalid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i=0; i<16; i++) regs[i] <= '0;
            aw_pending <= 1'b0;
            w_pending <= 1'b0;
            aw_index <= '0;
            w_data <= '0;
            w_strb <= '0;
            s_axi_bvalid <= 1'b0;
            s_axi_bresp <= 2'b00;
        end else begin
            if (s_axi_bvalid && s_axi_bready)
                s_axi_bvalid <= 1'b0;

            if (s_axi_awvalid && s_axi_awready) begin
                aw_pending <= 1'b1;
                aw_index <= s_axi_awaddr[5:2];
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_pending <= 1'b1;
                w_data <= s_axi_wdata;
                w_strb <= s_axi_wstrb;
            end

            if (aw_pending && w_pending) begin
                aw_pending <= 1'b0;
                w_pending <= 1'b0;
                s_axi_bvalid <= 1'b1;
                s_axi_bresp <= 2'b00;
                // Configuration is immutable during execution. CTRL can
                // still be cleared to re-arm its rising-edge launch bit.
                // STATUS is read-only; zero strobes are always a no-op.
                if (w_strb != 0 && aw_index != 1) begin
                    if (busy && (aw_index != 0 || (w_strb[0] && w_data[0])))
                        s_axi_bresp <= 2'b10;
                    else begin
                        for (int lane=0; lane<4; lane++)
                            if (w_strb[lane])
                                regs[aw_index][lane*8 +: 8] <= w_data[lane*8 +: 8];
                    end
                end
            end
        end
    end

    assign ctrl_reg = regs[0];
    assign ucode_base_reg = regs[2];
    assign ucode_len_reg = regs[3];
    assign ddr_base_wgt_reg = regs[5];
    assign exec_mode_reg = regs[14];
    assign status_reg = {29'd0, fault, done, busy};

    // Snapshot at AR acceptance, including volatile status bits.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata <= '0;
            s_axi_rresp <= 2'b00;
        end else begin
            if (s_axi_rvalid && s_axi_rready)
                s_axi_rvalid <= 1'b0;
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rdata <= s_axi_araddr[5:2] == 1
                             ? status_reg : regs[s_axi_araddr[5:2]];
                s_axi_rresp <= 2'b00;
                s_axi_rvalid <= 1'b1;
            end
        end
    end

endmodule
