// Row-wise signed INT8 Q4 LayerNorm. Epsilon = 2^-16 in real units.
// Accumulate exact integer population statistics; compute a Q16 square
// root using a 32-cycle restoring algorithm, then round the affine output.
`timescale 1ns/1ps
module layernorm_engine #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter MAX_HIDDEN_DIM = 64
)(
    input logic clk, rst_n, start,
    input logic [2:0] input_format, // low bits: 0=Q4, 1=Q10, 2=Q11; bit 2 selects RMSNorm
    output logic busy, done,
    input logic [$clog2(MAX_HIDDEN_DIM+1)-1:0] hidden_dim,
    input logic [DATA_WIDTH-1:0] data_in,
    input logic data_valid,
    input logic [DATA_WIDTH-1:0] gamma_in, beta_in,
    input logic param_valid,
    output logic [DATA_WIDTH-1:0] data_out,
    output logic out_valid
);
    localparam int CW=$clog2(MAX_HIDDEN_DIM+1);
    localparam int IW=$clog2(MAX_HIDDEN_DIM);
    typedef enum logic [2:0] {IDLE, COLLECT, STATS, SQRT, OUTPUT_ROW, DRAIN} state_t;
    state_t state;
    logic [CW-1:0] count, dim;
    logic [5:0] epsilon_shift;
    logic rms_hold;
    // For N <= MAX_HIDDEN_DIM and signed DATA_WIDTH-bit raw codes,
    // the sum needs DATA_WIDTH+ceil(log2(N)) signed bits, and the
    // nonnegative square sum needs 2*DATA_WIDTH-1+ceil(log2(N)) bits.
    localparam int SUM_W = ACC_WIDTH < DATA_WIDTH+$clog2(MAX_HIDDEN_DIM) ?
                           ACC_WIDTH : DATA_WIDTH+$clog2(MAX_HIDDEN_DIM);
    localparam int SUMSQ_W = ACC_WIDTH < 2*DATA_WIDTH-1+$clog2(MAX_HIDDEN_DIM) ?
                             ACC_WIDTH : 2*DATA_WIDTH-1+$clog2(MAX_HIDDEN_DIM);
    localparam int CENTER_W = SUM_W+1;
    // Gamma*centered << 16 and beta*positive 32-bit root, plus one bit.
    localparam int TOTAL_W = (DATA_WIDTH+CENTER_W+16 > DATA_WIDTH+33 ?
                             DATA_WIDTH+CENTER_W+16 : DATA_WIDTH+33)+1;
    logic signed [SUM_W-1:0] sum;
    logic [SUMSQ_W-1:0] sum_sq;
    logic signed [DATA_WIDTH-1:0] x_buf[0:MAX_HIDDEN_DIM-1];
    logic signed [DATA_WIDTH-1:0] gamma_buf[0:MAX_HIDDEN_DIM-1];
    logic signed [DATA_WIDTH-1:0] beta_buf[0:MAX_HIDDEN_DIM-1];
    logic [63:0] radicand, remainder;
    logic [31:0] root;
    logic [5:0] sqrt_step;
    logic [63:0] rem_next, trial;
    logic signed [63:0] dim_wide, sum_wide, variance_num;
    logic [4:0] prep_valid, prep_last;
    logic signed [CENTER_W-1:0] dim_x, centered;
    logic signed [DATA_WIDTH-1:0] gamma0, gamma1, beta0, beta1;
    logic signed [TOTAL_W-1:0] gamma_product, beta_product, total;
    logic [TOTAL_W-1:0] magnitude;
    logic sign_hold;
    logic [7:0] rounded_magnitude;
    logic ratio_valid;
    logic [1:0] ratio_tag;
    logic [DATA_WIDTH-1:0] rounded_output;
    assign busy=state!=IDLE;
    assign dim_wide=64'($signed({1'b0,dim}));
    assign sum_wide=64'(sum);
    // D = N*sum(x^2) - sum(x)^2, exact in raw-code units.
    assign variance_num=dim_wide*64'($signed({1'b0,sum_sq}))-(rms_hold ? 64'sd0 : sum_wide*sum_wide);
    assign rem_next=(remainder<<2)|{62'd0,radicand[63:62]};
    assign trial=({32'd0,root}<<2)|64'd1;
    // The row statistics remain stable until its final tagged output retires.
    // Register numerator stages, then stream one entry per cycle through division.
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            prep_valid<='0; prep_last<='0; dim_x<='0; centered<='0;
            gamma0<='0; gamma1<='0; beta0<='0; beta1<='0;
            gamma_product<='0; beta_product<='0; total<='0;
            magnitude<='0; sign_hold<=1'b0;
        end else begin
            prep_valid<={prep_valid[3:0],state==OUTPUT_ROW};
            prep_last<={prep_last[3:0],count==dim-1'b1};
            if(state==OUTPUT_ROW) begin
                dim_x<=CENTER_W'(dim_wide)*CENTER_W'(x_buf[count[IW-1:0]]);
                gamma0<=gamma_buf[count[IW-1:0]];
                beta0<=rms_hold ? '0 : beta_buf[count[IW-1:0]];
            end
            if(prep_valid[0]) begin
                centered<=dim_x-(rms_hold ? CENTER_W'(0) : CENTER_W'(sum));
                gamma1<=gamma0; beta1<=beta0;
            end
            if(prep_valid[1]) begin
                gamma_product<=(TOTAL_W'(gamma1)*TOTAL_W'(centered))<<<16;
                beta_product<=TOTAL_W'(beta1)*TOTAL_W'($signed({1'b0,root}));
            end
            if(prep_valid[2]) total<=gamma_product+beta_product;
            if(prep_valid[3]) begin
                sign_hold<=total<0;
                magnitude<=total<0 ? $unsigned(-total) : $unsigned(total);
            end
        end
    end
    bounded_round_div_pipe #(.WIDTH(TOTAL_W),.DEN_WIDTH(32),.TAG_WIDTH(2)) ratio (
        .clk(clk),.rst_n(rst_n),.in_valid(prep_valid[4]),.magnitude(magnitude),
        .denominator(root),.in_tag({prep_last[4],sign_hold}),
        .out_valid(ratio_valid),.rounded(rounded_magnitude),.out_tag(ratio_tag)
    );
    assign rounded_output=ratio_tag[0] ? DATA_WIDTH'(-$signed({1'b0,rounded_magnitude})) :
                          rounded_magnitude>=8'd128 ? DATA_WIDTH'(127) : DATA_WIDTH'(rounded_magnitude);

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; count<='0; dim<='0; sum<='0; sum_sq<='0; epsilon_shift<=6'd24; rms_hold<=1'b0;
            root<='0; radicand<='0; remainder<='0; sqrt_step<='0;
            done<=1'b0; out_valid<=1'b0; data_out<='0;
        end else begin
            done<=1'b0;
            out_valid<=1'b0;
            case(state)
                IDLE: if(start) begin
                    count<='0; sum<='0; sum_sq<='0; dim<=hidden_dim;
                    rms_hold<=input_format[2];
                    epsilon_shift<=input_format[1:0]==2'd2 ? 6'd38 : input_format[1:0]==2'd1 ? 6'd36 : 6'd24;
                    if(hidden_dim==0 || hidden_dim>CW'(MAX_HIDDEN_DIM)) done<=1'b1;
                    else state<=COLLECT;
                end
                // Each input arrives with the corresponding gamma/beta.
                COLLECT: if(data_valid && param_valid) begin
                    x_buf[count[IW-1:0]]<=$signed(data_in);
                    gamma_buf[count[IW-1:0]]<=$signed(gamma_in);
                    beta_buf[count[IW-1:0]]<=$signed(beta_in);
                    sum<=sum+SUM_W'($signed(data_in));
                    sum_sq<=sum_sq+SUMSQ_W'($signed(data_in))*SUMSQ_W'($signed(data_in));
                    if(count==dim-1'b1) begin count<='0; state<=STATS; end
                    else count<=count+1'b1;
                end
                STATS: begin
                    // Real epsilon 2^-16; numerator epsilon uses 2^(2F+16).
                    radicand<=$unsigned(variance_num<<<32)+$unsigned((dim_wide*dim_wide)<<<epsilon_shift);
                    remainder<='0; root<='0; sqrt_step<='0; state<=SQRT;
                end
                SQRT: begin
                    radicand<=radicand<<2;
                    if(rem_next>=trial) begin
                        remainder<=rem_next-trial;
                        root<=(root<<1)|32'd1;
                    end else begin
                        remainder<=rem_next;
                        root<=root<<1;
                    end
                    if(sqrt_step==31) state<=OUTPUT_ROW;
                    else sqrt_step<=sqrt_step+1'b1;
                end
                OUTPUT_ROW: begin
                    if(count==dim-1'b1) state<=DRAIN;
                    else count<=count+1'b1;
                end
                DRAIN: ;
                default: state<=IDLE;
            endcase
            if(ratio_valid) begin
                data_out<=rounded_output; out_valid<=1'b1;
                if(ratio_tag[1]) begin done<=1'b1; state<=IDLE; end
            end
        end
    end
endmodule
