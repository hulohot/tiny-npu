// SRAM-backed two-pass signed Q4 RMSNorm, dimensions 65..1024.
// No row-sized register storage. First pass computes the population sum of
// squares; second pass rereads each x and gamma and emits the normalized byte.
`timescale 1ns/1ps
module rmsnorm_wide_mem_engine #(
    parameter int DATA_WIDTH=8
)(
    input logic clk, rst_n, start,
    input logic [15:0] rows, dim, src_addr, dst_addr, gamma_addr,
    output logic busy, done,
    output logic [15:0] rd_addr, rd_addr_b,
    input logic [DATA_WIDTH-1:0] rd_data, rd_data_b,
    output logic rd_en, rd_en_b,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    // For 1024 signed INT8 codes, sum_sq <= 2^24, N*sum_sq <= 2^34.
    // Radicand includes 32 fractional bits plus epsilon and must support
    // values above 2^66; its restoring square root can reach 2^33.
    typedef enum logic [3:0] {IDLE, SUM_READ, SUM_CAPTURE, SUM_ACC, STAT_MULT,
        STAT_BUILD, SQRT_STEP, OUT_READ, OUT_CAPTURE, OUT_MULT, OUT_SCALE,
        OUT_DIV, OUT_WAIT, WRITE_OUT, COMPLETE} state_t;
    state_t state;
    logic [15:0] remaining, src_base, dst_base, g_base;
    logic [10:0] width, idx;
    logic [24:0] sum_sq;
    logic signed [DATA_WIDTH-1:0] x_hold, gamma_hold;
    localparam int SQUARE_W=2*DATA_WIDTH;
    logic [SQUARE_W-1:0] square;
    logic [34:0] stats_product;
    logic [20:0] width_sq;
    logic [67:0] radicand, remainder, rem_next, trial;
    logic [33:0] root;
    logic [5:0] sqrt_step;
    logic signed [2*DATA_WIDTH-1:0] product;
    logic signed [41:0] numerator;
    logic [41:0] magnitude;
    logic ratio_valid, ratio_sign;
    logic [7:0] rounded;
    logic [31:0] total_bytes, src_end, dst_end, gamma_end;
    logic valid_ranges, legal_launch;
    assign busy=state!=IDLE;
    assign done=state==COMPLETE;
    assign rd_addr=src_base+16'(idx);
    assign rd_addr_b=g_base+16'(idx);
    assign rd_en=(state==SUM_READ || state==OUT_READ);
    assign rd_en_b=state==OUT_READ;
    assign wr_addr=dst_base+16'(idx);
    assign wr_en=state==WRITE_OUT;
    assign square=$unsigned(SQUARE_W'(x_hold)*SQUARE_W'(x_hold));
    assign rem_next=(remainder<<2)|{66'd0,radicand[67:66]};
    assign trial=({34'd0,root}<<2)|68'd1;
    assign magnitude=numerator<0 ? $unsigned(-numerator) : $unsigned(numerator);
    // The second pass is safe in-place (same source and destination) or
    // out-of-place; overlapping shifted writes are not supported.
    assign total_bytes=32'(rows)*32'(dim);
    assign src_end=32'(src_addr)+total_bytes;
    assign dst_end=32'(dst_addr)+total_bytes;
    assign gamma_end=32'(gamma_addr)+32'(dim);
    assign valid_ranges=src_end<=32'd65536 && dst_end<=32'd65536 && gamma_end<=32'd65536 &&
        (src_addr==dst_addr || src_end<=32'(dst_addr) || dst_end<=32'(src_addr)) &&
        (gamma_end<=32'(dst_addr) || dst_end<=32'(gamma_addr));
    assign legal_launch=rows!=0 && dim>=16'd65 && dim<=16'd1024 && valid_ranges;

    bounded_round_div_pipe #(.WIDTH(42),.DEN_WIDTH(34),.TAG_WIDTH(1)) ratio (
        .clk(clk),.rst_n(rst_n),.in_valid(state==OUT_DIV),.magnitude(magnitude),
        .denominator(root),.in_tag(numerator<0),.out_valid(ratio_valid),
        .rounded(rounded),.out_tag(ratio_sign)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; remaining<='0; src_base<='0; dst_base<='0;
            g_base<='0; width<='0; idx<='0; sum_sq<='0;
            x_hold<='0; gamma_hold<='0; stats_product<='0; width_sq<='0;
            radicand<='0; remainder<='0; root<='0; sqrt_step<='0;
            product<='0; numerator<='0; wr_data<='0;
        end else begin
            case(state)
                IDLE: if(start) begin
                    remaining<=rows; width<=11'(dim); src_base<=src_addr;
                    dst_base<=dst_addr; g_base<=gamma_addr; idx<='0; sum_sq<='0;
                    state<=legal_launch ? SUM_READ : COMPLETE;
                end
                SUM_READ: state<=SUM_CAPTURE;
                SUM_CAPTURE: begin x_hold<=$signed(rd_data); state<=SUM_ACC; end
                SUM_ACC: begin
                    sum_sq<=sum_sq+25'(square);
                    if(idx==width-1'b1) state<=STAT_MULT;
                    else begin idx<=idx+1'b1; state<=SUM_READ; end
                end
                STAT_MULT: begin
                    stats_product<=35'(width)*35'(sum_sq);
                    width_sq<=21'(width)*21'(width);
                    state<=STAT_BUILD;
                end
                STAT_BUILD: begin
                    // Q4 RMS with epsilon 2^-16: N^2 * 2^24 in the scaled
                    // raw-code radicand. Preserve the old small-core format.
                    radicand<=(68'(stats_product)<<32)+(68'(width_sq)<<24);
                    remainder<='0; root<='0; sqrt_step<='0; idx<='0;
                    state<=SQRT_STEP;
                end
                SQRT_STEP: begin
                    radicand<=radicand<<2;
                    if(rem_next>=trial) begin
                        remainder<=rem_next-trial; root<=(root<<1)|34'd1;
                    end else begin
                        remainder<=rem_next; root<=root<<1;
                    end
                    if(sqrt_step==33) state<=OUT_READ;
                    else sqrt_step<=sqrt_step+1'b1;
                end
                OUT_READ: state<=OUT_CAPTURE;
                OUT_CAPTURE: begin
                    x_hold<=$signed(rd_data); gamma_hold<=$signed(rd_data_b);
                    state<=OUT_MULT;
                end
                OUT_MULT: begin product<=x_hold*gamma_hold; state<=OUT_SCALE; end
                OUT_SCALE: begin
                    numerator<=(42'(product)*$signed({31'd0,width}))<<<16;
                    state<=OUT_DIV;
                end
                OUT_DIV: state<=OUT_WAIT;
                OUT_WAIT: if(ratio_valid) begin
                    wr_data<=ratio_sign ? DATA_WIDTH'(-$signed({1'b0,rounded})) :
                        rounded>=8'd128 ? DATA_WIDTH'(127) : DATA_WIDTH'(rounded);
                    state<=WRITE_OUT;
                end
                WRITE_OUT: begin
                    if(idx==width-1'b1) begin
                        if(remaining==1) state<=COMPLETE;
                        else begin
                            remaining<=remaining-1'b1; src_base<=src_base+16'(width);
                            dst_base<=dst_base+16'(width); idx<='0; sum_sq<='0;
                            state<=SUM_READ;
                        end
                    end else begin idx<=idx+1'b1; state<=OUT_READ; end
                end
                COMPLETE: state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
