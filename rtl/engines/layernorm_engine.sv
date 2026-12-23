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
    logic signed [ACC_WIDTH-1:0] sum, sum_sq;
    logic signed [DATA_WIDTH-1:0] x_buf[0:MAX_HIDDEN_DIM-1];
    logic signed [DATA_WIDTH-1:0] gamma_buf[0:MAX_HIDDEN_DIM-1];
    logic signed [DATA_WIDTH-1:0] beta_buf[0:MAX_HIDDEN_DIM-1];
    logic [63:0] radicand, remainder;
    logic [31:0] root;
    logic [5:0] sqrt_step;
    logic [63:0] rem_next, trial;
    logic signed [63:0] dim_wide, sum_wide, variance_num, centered, total;
    logic [63:0] root_wide;
    assign busy=state!=IDLE;
    assign dim_wide=64'($signed({1'b0,dim}));
    assign sum_wide=64'(sum);
    // D = N*sum(x^2) - sum(x)^2, exact in raw-code units.
    assign variance_num=dim_wide*64'(sum_sq)-sum_wide*sum_wide;
    assign rem_next=(remainder<<2)|{62'd0,radicand[63:62]};
    assign trial=({32'd0,root}<<2)|64'd1;
    assign root_wide={32'd0,root};
    assign centered=dim_wide*64'(x_buf[count[IW-1:0]])-sum_wide;
    assign total=(64'(gamma_buf[count[IW-1:0]])*centered<<<16)
                 +64'(beta_buf[count[IW-1:0]])*$signed(root_wide);

    function automatic logic [DATA_WIDTH-1:0] rounded_sat(
        input logic signed [63:0] numerator,
        input logic [63:0] denominator
    );
        logic [63:0] magnitude, quotient, residue;
        logic signed [63:0] result;
        begin
            magnitude=numerator<0 ? $unsigned(-numerator) : $unsigned(numerator);
            quotient=magnitude/denominator;
            residue=magnitude%denominator;
            if ((residue<<1)>denominator ||
                ((residue<<1)==denominator && quotient[0])) quotient=quotient+1'b1;
            result=numerator<0 ? -$signed(quotient) : $signed(quotient);
            if(result>127) rounded_sat=DATA_WIDTH'(127);
            else if(result< -128) rounded_sat=DATA_WIDTH'(-128);
            else rounded_sat=DATA_WIDTH'(result);
        end
    endfunction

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
                    sum<=sum+ACC_WIDTH'($signed(data_in));
                    sum_sq<=sum_sq+ACC_WIDTH'($signed(data_in))*ACC_WIDTH'($signed(data_in));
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
                    data_out<=rounded_sat(total,root_wide);
                    out_valid<=1'b1;
                    if(count==dim-1'b1) begin done<=1'b1; state<=IDLE; end
                    else count<=count+1'b1;
                end
                default: state<=IDLE;
            endcase
        end
    end
endmodule
