// Process contiguous SRAM0 rows. Gamma/beta are shared across rows.
// Input and gamma use A/B together, then beta uses A; results write on A.
`timescale 1ns/1ps
module layernorm_mem_engine #(
    parameter DATA_WIDTH=8,
    parameter MAX_HIDDEN_DIM=64
)(
    input logic clk, rst_n, start,
    input logic [2:0] input_format,
    output logic busy, done,
    input logic [15:0] rows, dim, src_addr, dst_addr, gamma_addr, beta_addr,
    output logic [15:0] rd_addr, rd_addr_b,
    input logic [DATA_WIDTH-1:0] rd_data, rd_data_b,
    output logic rd_en, rd_en_b,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    localparam int CW=$clog2(MAX_HIDDEN_DIM+1);
    typedef enum logic [2:0] {IDLE, START_ROW, READ_X, READ_BETA, FEED, DRAIN, COMPLETE, WIDE} state_t;
    state_t state;
    logic [15:0] remaining, src_base, dst_base, g_base, b_base, idx, out_idx, width;
    logic [DATA_WIDTH-1:0] x_hold, gamma_hold;
    logic core_busy, core_done, core_valid;
    logic [2:0] format_hold;
    // Preserve the small core exactly; select wider Q4 RMS only.
    logic wide_start, wide_done, wide_busy;
    logic [15:0] wide_rd, wide_rd_b, wide_wr;
    logic wide_rd_en, wide_rd_en_b, wide_wr_en;
    logic [DATA_WIDTH-1:0] wide_data, small_data;
    assign wide_start=(state==IDLE && start && input_format==3'b100 && dim>16'(MAX_HIDDEN_DIM));
    rmsnorm_wide_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) wide (
        .clk(clk),.rst_n(rst_n),.start(wide_start),.busy(wide_busy),.done(wide_done),
        .rows(rows),.dim(dim),.src_addr(src_addr),.dst_addr(dst_addr),.gamma_addr(gamma_addr),
        .rd_addr(wide_rd),.rd_addr_b(wide_rd_b),.rd_data(rd_data),.rd_data_b(rd_data_b),
        .rd_en(wide_rd_en),.rd_en_b(wide_rd_en_b),.wr_addr(wide_wr),.wr_data(wide_data),.wr_en(wide_wr_en)
    );
    assign busy=state!=IDLE;
    assign done=state==COMPLETE;
    assign rd_addr=state==WIDE ? wide_rd : state==READ_BETA ? b_base+idx : src_base+idx;
    assign rd_addr_b=state==WIDE ? wide_rd_b : g_base+idx;
    assign rd_en=state==WIDE ? wide_rd_en : state==READ_X || state==READ_BETA;
    assign rd_en_b=state==WIDE ? wide_rd_en_b : state==READ_X;
    assign wr_addr=state==WIDE ? wide_wr : dst_base+out_idx;
    assign wr_en=state==WIDE ? wide_wr_en : state==DRAIN && core_valid;
    assign wr_data=state==WIDE ? wide_data : small_data;
    layernorm_engine #(.DATA_WIDTH(DATA_WIDTH),.MAX_HIDDEN_DIM(MAX_HIDDEN_DIM)) core (
        .clk(clk),.rst_n(rst_n),.start(state==START_ROW),.busy(core_busy),.done(core_done),
        .hidden_dim(CW'(width)),.input_format(format_hold),.data_in(x_hold),.data_valid(state==FEED),
        .gamma_in(gamma_hold),.beta_in(rd_data),.param_valid(state==FEED),
        .data_out(small_data),.out_valid(core_valid)
    );
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; remaining<='0; width<='0; src_base<='0; dst_base<='0;
            g_base<='0; b_base<='0; idx<='0; out_idx<='0; x_hold<='0; gamma_hold<='0; format_hold<='0;
        end else begin
            case(state)
                IDLE: if(start) begin
                    remaining<=rows; width<=dim; src_base<=src_addr; dst_base<=dst_addr;
                    g_base<=gamma_addr; b_base<=beta_addr; format_hold<=input_format;
                    state<=wide_start ? WIDE : rows==0 || dim==0 || dim>16'(MAX_HIDDEN_DIM) ? COMPLETE : START_ROW;
                end
                START_ROW: begin idx<='0; out_idx<='0; state<=READ_X; end
                READ_X: state<=READ_BETA;
                READ_BETA: begin x_hold<=rd_data; gamma_hold<=rd_data_b; state<=FEED; end
                FEED: if(idx==width-1'b1) state<=DRAIN;
                      else begin idx<=idx+1'b1; state<=READ_X; end
                DRAIN: if(core_valid) begin
                    if(core_done && !core_busy) begin
                        if(remaining==1) state<=COMPLETE;
                        else begin
                            remaining<=remaining-1'b1;
                            src_base<=src_base+width; dst_base<=dst_base+width;
                            state<=START_ROW;
                        end
                    end else out_idx<=out_idx+1'b1;
                end
                WIDE: if(wide_done && wide_busy) state<=COMPLETE;
                COMPLETE: state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
