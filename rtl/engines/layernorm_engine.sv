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
    input logic [1:0] input_format, // 0=Q4, 1=Q10, 2=Q11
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
    typedef enum logic [2:0] {IDLE, COLLECT, STATS, SQRT, OUTPUT_ROW} state_t;
    state_t state;
    logic [CW-1:0] count, dim;
    logic [5:0] epsilon_shift;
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
    logic signed [CENTER_W-1:0] centered;
    logic signed [TOTAL_W-1:0] total;
    logic [TOTAL_W-1:0] magnitude;
    logic [7:0] rounded_magnitude;
    logic [DATA_WIDTH-1:0] rounded_output;
    assign busy=state!=IDLE;
    assign dim_wide=64'($signed({1'b0,dim}));
    assign sum_wide=64'(sum);
    // D = N*sum(x^2) - sum(x)^2, exact in raw-code units.
    assign variance_num=dim_wide*64'($signed({1'b0,sum_sq}))-sum_wide*sum_wide;
    assign rem_next=(remainder<<2)|{62'd0,radicand[63:62]};
    assign trial=({32'd0,root}<<2)|64'd1;
    assign centered=CENTER_W'(dim_wide)*CENTER_W'(x_buf[count[IW-1:0]])-CENTER_W'(sum);
    assign total=(TOTAL_W'(gamma_buf[count[IW-1:0]])*TOTAL_W'(centered)<<<16)
                 +TOTAL_W'(beta_buf[count[IW-1:0]])*TOTAL_W'($signed({1'b0,root}));
    assign magnitude=total<0 ? $unsigned(-total) : $unsigned(total);
    bounded_round_div #(.WIDTH(TOTAL_W),.DEN_WIDTH(32)) ratio (
        .magnitude(magnitude),.denominator(root),.rounded(rounded_magnitude)
    );
    assign rounded_output=total<0 ? DATA_WIDTH'(-$signed({1'b0,rounded_magnitude})) :
                          rounded_magnitude>=8'd128 ? DATA_WIDTH'(127) : DATA_WIDTH'(rounded_magnitude);

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; count<='0; dim<='0; sum<='0; sum_sq<='0; epsilon_shift<=6'd24;
            root<='0; radicand<='0; remainder<='0; sqrt_step<='0;
            done<=1'b0; out_valid<=1'b0; data_out<='0;
        end else begin
            done<=1'b0;
            out_valid<=1'b0;
            case(state)
                IDLE: if(start) begin
                    count<='0; sum<='0; sum_sq<='0; dim<=hidden_dim;
                    epsilon_shift<=input_format==2'd2 ? 6'd38 : input_format==2'd1 ? 6'd36 : 6'd24;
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
                    data_out<=rounded_output;
                    out_valid<=1'b1;
                    if(count==dim-1'b1) begin done<=1'b1; state<=IDLE; end
                    else count<=count+1'b1;
                end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
