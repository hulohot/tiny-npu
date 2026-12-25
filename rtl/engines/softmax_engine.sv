// One row of stable signed INT8 Q4 softmax. Probability code = round-even(127*p).
// Constant Q24 exponential ROM indexed by nonnegative, widened max-x.
`timescale 1ns/1ps
module softmax_engine #(
    parameter DATA_WIDTH=8,
    parameter MAX_SEQ_LEN=16
)(
    input logic clk,rst_n,start,
    output logic busy,done,
    input logic [$clog2(MAX_SEQ_LEN+1)-1:0] seq_len,
    input logic causal_mask,
    input logic [$clog2(MAX_SEQ_LEN)-1:0] row_in,
    input logic [DATA_WIDTH-1:0] data_in,
    input logic data_valid,
    output logic [DATA_WIDTH-1:0] data_out,
    output logic out_valid
);
    localparam int CW=$clog2(MAX_SEQ_LEN+1);
    localparam int IW=$clog2(MAX_SEQ_LEN);
    localparam logic [24:0] EXP_LUT [0:255] = '{
        25'h1000000, 25'h0F07D60, 25'h0E1EB51, 25'h0D43B41, 25'h0C75F7D, 25'h0BB4B29, 25'h0AFF231, 25'h0A54939,
        25'h09B4598, 25'h091DD4A, 25'h08906E5, 25'h080B992, 25'h078ED04, 25'h071996C, 25'h06AB778, 25'h0644044,
        25'h05E2D59, 25'h05878A3, 25'h0531C6D, 25'h04E135A, 25'h0495861, 25'h044E6C6, 25'h040BA19, 25'h03CCE2A,
        25'h0391F0F, 25'h035A918, 25'h03268CE, 25'h02F5AF1, 25'h02C7C73, 25'h029CA75, 25'h0274245, 25'h024E15B,
        25'h022A555, 25'h0208BF8, 25'h01E9329, 25'h01CB8EF, 25'h01AFB72, 25'h01958F1, 25'h017CFCC, 25'h0165E79,
        25'h0150386, 25'h013BD98, 25'h0128B69, 25'h0116BC8, 25'h0105D94, 25'h00F5FBE, 25'h00E714A, 25'h00D9148,
        25'h00CBED8, 25'h00BF929, 25'h00B3F73, 25'h00A90FE, 25'h009ED1B, 25'h0095326, 25'h008C285, 25'h0083AA7,
        25'h007BB04, 25'h007431D, 25'h006D27A, 25'h00668A9, 25'h0060542, 25'h005A7E1, 25'h0055028, 25'h004FDC0,
        25'h004B055, 25'h004679C, 25'h004234A, 25'h003E31D, 25'h003A6D2, 25'h0036E2F, 25'h00338FA, 25'h00306FE,
        25'h002D80A, 25'h002ABEE, 25'h002827E, 25'h0025B91, 25'h00236FF, 25'h00214A5, 25'h001F460, 25'h001D60F,
        25'h001B994, 25'h0019ED3, 25'h00185B1, 25'h0016E15, 25'h00157E7, 25'h0014311, 25'h0012F7E, 25'h0011D1B,
        25'h0010BD5, 25'h000FB9B, 25'h000EC5C, 25'h000DE0A, 25'h000D096, 25'h000C3F3, 25'h000B814, 25'h000ACED,
        25'h000A273, 25'h000989B, 25'h0008F5C, 25'h00086AC, 25'h0007E84, 25'h00076D9, 25'h0006FA6, 25'h00068E2,
        25'h0006288, 25'h0005C8F, 25'h00056F4, 25'h00051AF, 25'h0004CBC, 25'h0004816, 25'h00043B8, 25'h0003F9E,
        25'h0003BC3, 25'h0003824, 25'h00034BD, 25'h000318B, 25'h0002E8B, 25'h0002BB9, 25'h0002913, 25'h0002696,
        25'h000243F, 25'h000220D, 25'h0001FFD, 25'h0001E0D, 25'h0001C3B, 25'h0001A85, 25'h00018EA, 25'h0001767,
        25'h00015FC, 25'h00014A7, 25'h0001367, 25'h000123A, 25'h000111F, 25'h0001016, 25'h0000F1C, 25'h0000E32,
        25'h0000D56, 25'h0000C87, 25'h0000BC5, 25'h0000B0E, 25'h0000A63, 25'h00009C1, 25'h000092A, 25'h000089C,
        25'h0000816, 25'h0000799, 25'h0000723, 25'h00006B4, 25'h000064C, 25'h00005EB, 25'h000058F, 25'h0000539,
        25'h00004E8, 25'h000049C, 25'h0000454, 25'h0000411, 25'h00003D2, 25'h0000397, 25'h000035F, 25'h000032B,
        25'h00002FA, 25'h00002CC, 25'h00002A0, 25'h0000277, 25'h0000251, 25'h000022D, 25'h000020B, 25'h00001EC,
        25'h00001CE, 25'h00001B2, 25'h0000198, 25'h000017F, 25'h0000168, 25'h0000152, 25'h000013E, 25'h000012A,
        25'h0000118, 25'h0000107, 25'h00000F7, 25'h00000E8, 25'h00000DA, 25'h00000CD, 25'h00000C1, 25'h00000B5,
        25'h00000AA, 25'h00000A0, 25'h0000096, 25'h000008D, 25'h0000084, 25'h000007C, 25'h0000075, 25'h000006E,
        25'h0000067, 25'h0000061, 25'h000005B, 25'h0000055, 25'h0000050, 25'h000004B, 25'h0000047, 25'h0000043,
        25'h000003F, 25'h000003B, 25'h0000037, 25'h0000034, 25'h0000031, 25'h000002E, 25'h000002B, 25'h0000028,
        25'h0000026, 25'h0000024, 25'h0000021, 25'h000001F, 25'h000001E, 25'h000001C, 25'h000001A, 25'h0000018,
        25'h0000017, 25'h0000016, 25'h0000014, 25'h0000013, 25'h0000012, 25'h0000011, 25'h0000010, 25'h000000F,
        25'h000000E, 25'h000000D, 25'h000000C, 25'h000000C, 25'h000000B, 25'h000000A, 25'h000000A, 25'h0000009,
        25'h0000008, 25'h0000008, 25'h0000007, 25'h0000007, 25'h0000007, 25'h0000006, 25'h0000006, 25'h0000005,
        25'h0000005, 25'h0000005, 25'h0000005, 25'h0000004, 25'h0000004, 25'h0000004, 25'h0000004, 25'h0000003,
        25'h0000003, 25'h0000003, 25'h0000003, 25'h0000003, 25'h0000002, 25'h0000002, 25'h0000002, 25'h0000002
    };
    typedef enum logic [2:0] {IDLE,COLLECT,EXP_DELTA,EXP_BANKS,EXP_SELECT,EXP_ACCUM,NORMALIZE,DRAIN} state_t;
    state_t state;
    logic [CW-1:0] count,width,valid_count;
    logic signed [DATA_WIDTH-1:0] max_val;
    logic signed [DATA_WIDTH-1:0] row_buf[0:MAX_SEQ_LEN-1];
    logic [28:0] sum;
    logic [8:0] delta;
    logic [7:0] delta_hold;
    logic exp_eligible;
    logic [24:0] exp_banks [0:15];
    logic [24:0] exp_val;
    logic [24:0] exp_buf [0:MAX_SEQ_LEN-1];
    for(genvar bank=0;bank<16;bank++) begin : gen_exp_bank
        // Slice each constant bank *before* the run-time selection. This
        // also avoids synthesizing sixteen copies of a full-ROM barrel mux.
        localparam logic [399:0] BankLut={
            EXP_LUT[16*bank+15],
            EXP_LUT[16*bank+14],
            EXP_LUT[16*bank+13],
            EXP_LUT[16*bank+12],
            EXP_LUT[16*bank+11],
            EXP_LUT[16*bank+10],
            EXP_LUT[16*bank+9],
            EXP_LUT[16*bank+8],
            EXP_LUT[16*bank+7],
            EXP_LUT[16*bank+6],
            EXP_LUT[16*bank+5],
            EXP_LUT[16*bank+4],
            EXP_LUT[16*bank+3],
            EXP_LUT[16*bank+2],
            EXP_LUT[16*bank+1],
            EXP_LUT[16*bank+0]
        };
        always_ff @(posedge clk) begin
            if(state==EXP_BANKS)
                exp_banks[bank]<=BankLut[25*int'(delta_hold[3:0])+:25];
        end
    end
    assign busy=state!=IDLE;
    // With max taken only over valid entries, a valid delta lies in 0..255.
    assign delta=9'($signed(max_val))-9'($signed(row_buf[count[IW-1:0]]));

    logic [31:0] numerator;
    logic num_valid, num_last;
    logic exp_read_valid, exp_read_last;
    logic [24:0] exp_read;
    logic [7:0] rounded;
    logic ratio_valid, ratio_last;
    // Register numerator before the exact seven-stage quotient pipeline.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            numerator<='0; num_valid<=1'b0; num_last<=1'b0;
            exp_read<='0; exp_read_valid<=1'b0; exp_read_last<=1'b0;
        end else begin
            exp_read_valid<=state==NORMALIZE;
            if(state==NORMALIZE) begin
                exp_read<=exp_buf[count[IW-1:0]];
                exp_read_last<=count==width-1'b1;
            end
            num_valid<=exp_read_valid;
            if(exp_read_valid) begin
                numerator<=(32'(exp_read)<<7)-32'(exp_read);
                num_last<=exp_read_last;
            end
        end
    end
    bounded_round_div_pipe #(.WIDTH(32),.DEN_WIDTH(29),.TAG_WIDTH(1)) ratio (
        .clk(clk),.rst_n(rst_n),.in_valid(num_valid),.magnitude(numerator),
        .denominator(sum),.in_tag(num_last),.out_valid(ratio_valid),
        .rounded(rounded),.out_tag(ratio_last)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE; count<='0; width<='0; valid_count<='0;
            max_val<=DATA_WIDTH'(-128);sum<='0;data_out<='0;done<=1'b0;out_valid<=1'b0;
            delta_hold<='0; exp_eligible<=1'b0; exp_val<='0;
        end else begin
            done<=1'b0;out_valid<=1'b0;
            case(state)
                IDLE: if(start) begin
                    count<='0;width<=seq_len;sum<='0;max_val<=DATA_WIDTH'(-128);
                    valid_count<=causal_mask && CW'(row_in)+CW'(1)<seq_len ? CW'(row_in)+CW'(1):seq_len;
                    if(seq_len==0 || seq_len>CW'(MAX_SEQ_LEN)) done<=1'b1;
                    else state<=COLLECT;
                end
                COLLECT: if(data_valid) begin
                    row_buf[count[IW-1:0]]<=$signed(data_in);
                    if(count<valid_count && $signed(data_in)>max_val) max_val<=$signed(data_in);
                    if(count==width-1'b1) begin count<='0;state<=EXP_DELTA;end
                    else count<=count+1'b1;
                end
                EXP_DELTA: begin
                    delta_hold<=delta[7:0];
                    exp_eligible<=count<valid_count && !delta[8];
                    state<=EXP_BANKS;
                end
                // Partition the constant exponential ROM into sixteen
                // small tables. Register bank values before the high-nibble
                // selection; retain each exact exponent for normalization.
                EXP_BANKS: state<=EXP_SELECT;
                EXP_SELECT: begin
                    exp_val<=exp_eligible ? exp_banks[delta_hold[7:4]] : 25'd0;
                    state<=EXP_ACCUM;
                end
                EXP_ACCUM: begin
                    sum<=sum+29'(exp_val);
                    exp_buf[count[IW-1:0]]<=exp_val;
                    if(count==width-1'b1) begin count<='0;state<=NORMALIZE;end
                    else begin count<=count+1'b1;state<=EXP_DELTA;end
                end
                NORMALIZE: begin
                    if(count==width-1'b1) state<=DRAIN;
                    else count<=count+1'b1;
                end
                DRAIN: ;
                default: state<=IDLE;
            endcase
            if(ratio_valid) begin
                data_out<=DATA_WIDTH'(rounded); out_valid<=1'b1;
                if(ratio_last) begin done<=1'b1; state<=IDLE; end
            end
        end
    end
endmodule
