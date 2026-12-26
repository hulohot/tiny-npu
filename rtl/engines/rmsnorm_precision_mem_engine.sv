// Two-pass signed INT16 RMSNorm over byte-addressed SRAM.
// Fixed bounds: N=1..1024, fractions [-16,16], epsilon 2^-E, E=16..24.
// No row-sized register cache. Restoring sqrt and unsigned division have
// fixed iteration counts; sign/nearest-even/saturation are applied once.
`timescale 1ns/1ps
module rmsnorm_precision_mem_engine #(
    parameter int DATA_WIDTH=8
)(
    input logic clk, rst_n, start,
    input logic [15:0] rows, dim, src_addr, dst_addr, gamma_addr,
    input logic signed [7:0] input_frac, gamma_frac, output_frac,
    input logic [7:0] epsilon_shift,
    output logic busy, done,
    output logic [15:0] rd_addr, rd_addr_b,
    input logic [DATA_WIDTH-1:0] rd_data, rd_data_b,
    output logic rd_en, rd_en_b,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    typedef enum logic [3:0] {IDLE,SUM_READ,SUM_CAPTURE,SUM_ACC,STAT_MULT,
        STAT_BUILD,SQRT_STEP,OUT_READ,OUT_CAPTURE,OUT_MULT,OUT_SCALE,
        DIV_PREP,DIV_STEP,ROUND_OUT,WRITE_OUT,COMPLETE} state_t;
    state_t state;
    logic [15:0] remaining,src_base,dst_base,g_base;
    logic [10:0] width,idx;
    logic byte_high;
    logic [6:0] epsilon_exp,numerator_exp;
    logic [40:0] sum_sq;
    logic signed [15:0] x_hold,gamma_hold,result;
    logic [31:0] square;
    logic [50:0] stats_product;
    logic [20:0] width_sq;
    logic [115:0] radicand,sqrt_rem,sqrt_rem_next,trial;
    logic [57:0] root;
    logic [5:0] sqrt_step;
    logic signed [31:0] product;
    logic signed [41:0] product_n;
    logic [107:0] dividend;
    logic [58:0] div_rem,div_rem_next,div_den;
    logic [16:0] quotient;
    logic [17:0] rounded;
    logic [6:0] div_step;
    logic neg,div_bit;
    logic [31:0] total_bytes,src_end,dst_end,gamma_end;
    logic legal_launch;
    assign busy=state!=IDLE;
    assign done=state==COMPLETE;
    assign rd_addr=src_base+(16'(idx)<<1)+16'(byte_high);
    assign rd_addr_b=g_base+(16'(idx)<<1)+16'(byte_high);
    assign rd_en=state==SUM_READ || state==OUT_READ;
    assign rd_en_b=state==OUT_READ;
    assign wr_addr=dst_base+(16'(idx)<<1)+16'(byte_high);
    assign wr_data=byte_high ? DATA_WIDTH'(result[15:8]) : DATA_WIDTH'(result[7:0]);
    assign wr_en=state==WRITE_OUT;
    assign square=$unsigned(32'(x_hold)*32'(x_hold));
    assign sqrt_rem_next=(sqrt_rem<<2)|{114'd0,radicand[115:114]};
    assign trial=({58'd0,root}<<2)|116'd1;
    assign div_den={1'b0,root};
    assign div_rem_next=(div_rem<<1)|{58'd0,dividend[107]};
    assign div_bit=div_rem_next>=div_den;
    // Nearest even, magnitude before restoring sign. The extra bit
    // prevents a saturated quotient rounding around to zero.
    assign rounded={1'b0,quotient} + 18'(((div_rem<<1)>div_den) ||
        (((div_rem<<1)==div_den) && quotient[0]));
    assign total_bytes=32'(rows)*32'(dim)*32'd2;
    assign src_end=32'(src_addr)+total_bytes;
    assign dst_end=32'(dst_addr)+total_bytes;
    assign gamma_end=32'(gamma_addr)+32'(dim)*32'd2;
    assign legal_launch=rows!=0 && dim!=0 && dim<=16'd1024 &&
        input_frac>=-8'sd16 && input_frac<=8'sd16 &&
        gamma_frac>=-8'sd16 && gamma_frac<=8'sd16 &&
        output_frac>=-8'sd16 && output_frac<=8'sd16 &&
        epsilon_shift>=8'd16 && epsilon_shift<=8'd24 &&
        src_end<=32'd65536 && dst_end<=32'd65536 && gamma_end<=32'd65536 &&
        (src_addr==dst_addr || src_end<=32'(dst_addr) || dst_end<=32'(src_addr)) &&
        (gamma_end<=32'(dst_addr) || dst_end<=32'(gamma_addr));
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE;remaining<='0;src_base<='0;dst_base<='0;g_base<='0;
            width<='0;idx<='0;byte_high<=0;epsilon_exp<='0;numerator_exp<='0;
            sum_sq<='0;x_hold<='0;gamma_hold<='0;result<='0;
            stats_product<='0;width_sq<='0;radicand<='0;sqrt_rem<='0;root<='0;sqrt_step<='0;
            product<='0;product_n<='0;dividend<='0;div_rem<='0;quotient<='0;div_step<='0;neg<=0;
        end else begin
            case(state)
                IDLE: if(start) begin
                    remaining<=rows;width<=11'(dim);src_base<=src_addr;dst_base<=dst_addr;g_base<=gamma_addr;
                    epsilon_exp<=7'(10'sd64+($signed(10'(input_frac))<<<1)-$signed({2'b0,epsilon_shift}));
                    numerator_exp<=7'(10'sd32+$signed(10'(output_frac))-$signed(10'(gamma_frac)));
                    idx<='0;sum_sq<='0;byte_high<=0;
                    state<=legal_launch ? SUM_READ : COMPLETE;
                end
                SUM_READ: state<=SUM_CAPTURE;
                SUM_CAPTURE: begin
                    if(!byte_high) begin x_hold[7:0]<=rd_data;byte_high<=1;state<=SUM_READ;end
                    else begin x_hold[15:8]<=rd_data;byte_high<=0;state<=SUM_ACC;end
                end
                SUM_ACC: begin
                    sum_sq<=sum_sq+41'(square);
                    if(idx==width-1'b1) state<=STAT_MULT;
                    else begin idx<=idx+1'b1;state<=SUM_READ;end
                end
                STAT_MULT: begin
                    stats_product<=51'(sum_sq)*51'(width);
                    width_sq<=21'(width)*21'(width);
                    state<=STAT_BUILD;
                end
                STAT_BUILD: begin
                    // N*S*2^64 + N^2*2^(64+2*input_frac-epsilon_shift).
                    radicand<=(116'(stats_product)<<64)+(116'(width_sq)<<epsilon_exp);
                    sqrt_rem<='0;root<='0;sqrt_step<='0;idx<='0;
                    state<=SQRT_STEP;
                end
                SQRT_STEP: begin
                    radicand<=radicand<<2;
                    if(sqrt_rem_next>=trial) begin sqrt_rem<=sqrt_rem_next-trial;root<=(root<<1)|58'd1;end
                    else begin sqrt_rem<=sqrt_rem_next;root<=root<<1;end
                    if(sqrt_step==6'd57) state<=OUT_READ;
                    else sqrt_step<=sqrt_step+1'b1;
                end
                OUT_READ: state<=OUT_CAPTURE;
                OUT_CAPTURE: begin
                    if(!byte_high) begin x_hold[7:0]<=rd_data;gamma_hold[7:0]<=rd_data_b;byte_high<=1;state<=OUT_READ;end
                    else begin x_hold[15:8]<=rd_data;gamma_hold[15:8]<=rd_data_b;byte_high<=0;state<=OUT_MULT;end
                end
                OUT_MULT: begin product<=x_hold*gamma_hold;state<=OUT_SCALE;end
                OUT_SCALE: begin product_n<=$signed(42'(product))*$signed({31'd0,width});state<=DIV_PREP;end
                DIV_PREP: begin
                    neg<=product_n<0;
                    dividend<=108'(product_n<0 ? $unsigned(-product_n) : $unsigned(product_n))<<numerator_exp;
                    quotient<='0;div_rem<='0;div_step<='0;state<=DIV_STEP;
                end
                DIV_STEP: begin
                    dividend<=dividend<<1;
                    div_rem<=div_bit ? div_rem_next-div_den : div_rem_next;
                    quotient<=quotient[16] ? 17'h1ffff : {quotient[15:0],div_bit};
                    if(div_step==7'd107) state<=ROUND_OUT;
                    else div_step<=div_step+1'b1;
                end
                ROUND_OUT: begin
                    if(neg) result<=rounded>=18'd32768 ? -16'sd32768 : -$signed(rounded[15:0]);
                    else result<=rounded>=18'd32767 ? 16'sd32767 : $signed(rounded[15:0]);
                    state<=WRITE_OUT;
                end
                WRITE_OUT: begin
                    if(!byte_high) byte_high<=1;
                    else begin
                        byte_high<=0;
                        if(idx==width-1'b1) begin
                            if(remaining==1) state<=COMPLETE;
                            else begin
                                remaining<=remaining-1'b1;src_base<=src_base+(16'(width)<<1);
                                dst_base<=dst_base+(16'(width)<<1);idx<='0;sum_sq<='0;state<=SUM_READ;
                            end
                        end else begin idx<=idx+1'b1;state<=OUT_READ;end
                    end
                end
                COMPLETE: state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
