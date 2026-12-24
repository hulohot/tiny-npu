// Exact unsigned ratio rounded to nearest-even and clamped to 128.
// The consumers only require an 8-bit magnitude. A full-width
// quotient/remainder operator is unnecessary: detect saturation before
// generating the seven possible quotient bits by restoring subtraction.
`timescale 1ns/1ps
module bounded_round_div #(
    parameter WIDTH=42,
    parameter DEN_WIDTH=32
)(
    input logic [WIDTH-1:0] magnitude,
    input logic [DEN_WIDTH-1:0] denominator,
    output logic [7:0] rounded
);
    localparam int W = WIDTH > DEN_WIDTH+8 ? WIDTH : DEN_WIDTH+8;
    logic [W-1:0] den,rem,trial;
    logic [6:0] quotient;
    logic round_up;
    always_comb begin
        den = W'(denominator);
        rem = W'(magnitude);
        trial = '0;
        quotient = '0;
        round_up = 1'b0;
        rounded = '0;
        if (den != 0) begin
            if (rem >= (den<<7)) begin
                rounded = 8'd128;
            end else begin
                // Invariant: 0 <= magnitude/den < 128. At each step
                // remove the next power-of-two multiple if it fits.
                for (int bit_idx=6;bit_idx>=0;bit_idx--) begin
                    trial=den<<bit_idx;
                    if(rem>=trial) begin
                        rem=rem-trial;
                        quotient[bit_idx]=1'b1;
                    end
                end
                // rem < den, so 2*rem fits W; tie selects even q.
                round_up=(rem<<1)>den || ((rem<<1)==den && quotient[0]);
                rounded={1'b0,quotient}+8'(round_up);
            end
        end
    end
endmodule
