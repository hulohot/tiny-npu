// One accepted value per clock, exact rounded magnitude and an aligned tag.
// The seven restoring quotient decisions are separate register stages.
`timescale 1ns/1ps
module bounded_round_div_pipe #(
    parameter WIDTH=42,
    parameter DEN_WIDTH=32,
    parameter TAG_WIDTH=2
)(
    input logic clk, rst_n,
    input logic in_valid,
    input logic [WIDTH-1:0] magnitude,
    input logic [DEN_WIDTH-1:0] denominator,
    input logic [TAG_WIDTH-1:0] in_tag,
    output logic out_valid,
    output logic [7:0] rounded,
    output logic [TAG_WIDTH-1:0] out_tag
);
    localparam int W = WIDTH > DEN_WIDTH+8 ? WIDTH : DEN_WIDTH+8;
    logic [7:0] valid, zero_den, saturated;
    logic [W-1:0] rem [0:7];
    logic [DEN_WIDTH-1:0] den [0:7];
    logic [6:0] quotient [0:7];
    logic [TAG_WIDTH-1:0] tag [0:7];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid[0]<=1'b0; zero_den[0]<=1'b0; saturated[0]<=1'b0;
            rem[0]<='0; den[0]<='0; quotient[0]<='0; tag[0]<='0;
        end else begin
            valid[0]<=in_valid;
            if (in_valid) begin
                zero_den[0]<=denominator=='0;
                saturated[0]<=W'(magnitude)>=(W'(denominator)<<7);
                rem[0]<=W'(magnitude); den[0]<=denominator;
                quotient[0]<='0; tag[0]<=in_tag;
            end
        end
    end
    for (genvar stage=1; stage<=7; stage++) begin : gen_div
        localparam int BIT_IDX=7-stage;
        logic [W-1:0] trial;
        logic take;
        assign trial=W'(den[stage-1])<<BIT_IDX;
        assign take=rem[stage-1]>=trial;
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                valid[stage]<=1'b0; zero_den[stage]<=1'b0; saturated[stage]<=1'b0;
                rem[stage]<='0; den[stage]<='0; quotient[stage]<='0; tag[stage]<='0;
            end else begin
                valid[stage]<=valid[stage-1];
                if (valid[stage-1]) begin
                    zero_den[stage]<=zero_den[stage-1];
                    saturated[stage]<=saturated[stage-1];
                    den[stage]<=den[stage-1]; tag[stage]<=tag[stage-1];
                    rem[stage]<=take ? rem[stage-1]-trial : rem[stage-1];
                    quotient[stage]<=quotient[stage-1] | (7'(take)<<BIT_IDX);
                end
            end
        end
    end
    logic round_up;
    assign round_up=(rem[7]<<1)>W'(den[7]) ||
                    ((rem[7]<<1)==W'(den[7]) && quotient[7][0]);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid<=1'b0; rounded<='0; out_tag<='0;
        end else begin
            out_valid<=valid[7];
            if (valid[7]) begin
                out_tag<=tag[7];
                rounded<=zero_den[7] ? 8'd0 : saturated[7] ? 8'd128 :
                         {1'b0,quotient[7]}+8'(round_up);
            end
        end
    end
endmodule
