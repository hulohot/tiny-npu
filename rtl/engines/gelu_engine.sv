// Signed INT8, four fractional bits (code/16). The constant ROM is
// generated offline from round-to-nearest-even of the tanh approximation.
// No real-valued operators or exponential overflow in the hardware.
`timescale 1ns/1ps
module gelu_engine #(
    parameter DATA_WIDTH = 8,
    parameter MAX_ELEMENTS = 4096
)(
    input logic clk, rst_n, start,
    input logic high_precision, silu_mode, // Q10 input/output if set, else Q4
    output logic busy, done,
    input logic [$clog2(MAX_ELEMENTS+1)-1:0] num_elements,
    input logic [DATA_WIDTH-1:0] data_in,
    input logic data_valid,
    output logic [DATA_WIDTH-1:0] data_out,
    output logic out_valid
);
    localparam logic [7:0] LUT [0:255] = '{
        8'h00, 8'h01, 8'h01, 8'h02, 8'h02, 8'h03, 8'h04, 8'h05,
        8'h06, 8'h06, 8'h07, 8'h08, 8'h09, 8'h0A, 8'h0B, 8'h0C,
        8'h0D, 8'h0F, 8'h10, 8'h11, 8'h12, 8'h13, 8'h14, 8'h15,
        8'h16, 8'h18, 8'h19, 8'h1A, 8'h1B, 8'h1C, 8'h1D, 8'h1E,
        8'h1F, 8'h20, 8'h21, 8'h23, 8'h24, 8'h25, 8'h26, 8'h27,
        8'h28, 8'h29, 8'h2A, 8'h2B, 8'h2C, 8'h2D, 8'h2E, 8'h2F,
        8'h30, 8'h31, 8'h32, 8'h33, 8'h34, 8'h35, 8'h36, 8'h37,
        8'h38, 8'h39, 8'h3A, 8'h3B, 8'h3C, 8'h3D, 8'h3E, 8'h3F,
        8'h40, 8'h41, 8'h42, 8'h43, 8'h44, 8'h45, 8'h46, 8'h47,
        8'h48, 8'h49, 8'h4A, 8'h4B, 8'h4C, 8'h4D, 8'h4E, 8'h4F,
        8'h50, 8'h51, 8'h52, 8'h53, 8'h54, 8'h55, 8'h56, 8'h57,
        8'h58, 8'h59, 8'h5A, 8'h5B, 8'h5C, 8'h5D, 8'h5E, 8'h5F,
        8'h60, 8'h61, 8'h62, 8'h63, 8'h64, 8'h65, 8'h66, 8'h67,
        8'h68, 8'h69, 8'h6A, 8'h6B, 8'h6C, 8'h6D, 8'h6E, 8'h6F,
        8'h70, 8'h71, 8'h72, 8'h73, 8'h74, 8'h75, 8'h76, 8'h77,
        8'h78, 8'h79, 8'h7A, 8'h7B, 8'h7C, 8'h7D, 8'h7E, 8'h7F,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'hFF, 8'hFF,
        8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF,
        8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE,
        8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD,
        8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFF, 8'hFF, 8'h00
    };
    localparam logic [7:0] LUT_Q10 [0:255] = '{
        8'h00, 8'h01, 8'h01, 8'h02, 8'h02, 8'h03, 8'h03, 8'h04,
        8'h04, 8'h05, 8'h05, 8'h06, 8'h06, 8'h07, 8'h07, 8'h08,
        8'h08, 8'h09, 8'h09, 8'h0A, 8'h0A, 8'h0B, 8'h0B, 8'h0C,
        8'h0C, 8'h0D, 8'h0D, 8'h0E, 8'h0E, 8'h0F, 8'h0F, 8'h10,
        8'h10, 8'h11, 8'h11, 8'h12, 8'h13, 8'h13, 8'h14, 8'h14,
        8'h15, 8'h15, 8'h16, 8'h16, 8'h17, 8'h17, 8'h18, 8'h18,
        8'h19, 8'h19, 8'h1A, 8'h1B, 8'h1B, 8'h1C, 8'h1C, 8'h1D,
        8'h1D, 8'h1E, 8'h1E, 8'h1F, 8'h1F, 8'h20, 8'h20, 8'h21,
        8'h22, 8'h22, 8'h23, 8'h23, 8'h24, 8'h24, 8'h25, 8'h25,
        8'h26, 8'h27, 8'h27, 8'h28, 8'h28, 8'h29, 8'h29, 8'h2A,
        8'h2A, 8'h2B, 8'h2C, 8'h2C, 8'h2D, 8'h2D, 8'h2E, 8'h2E,
        8'h2F, 8'h30, 8'h30, 8'h31, 8'h31, 8'h32, 8'h32, 8'h33,
        8'h34, 8'h34, 8'h35, 8'h35, 8'h36, 8'h36, 8'h37, 8'h38,
        8'h38, 8'h39, 8'h39, 8'h3A, 8'h3B, 8'h3B, 8'h3C, 8'h3C,
        8'h3D, 8'h3D, 8'h3E, 8'h3F, 8'h3F, 8'h40, 8'h40, 8'h41,
        8'h42, 8'h42, 8'h43, 8'h43, 8'h44, 8'h45, 8'h45, 8'h46,
        8'hC6, 8'hC7, 8'hC7, 8'hC8, 8'hC8, 8'hC8, 8'hC9, 8'hC9,
        8'hCA, 8'hCA, 8'hCA, 8'hCB, 8'hCB, 8'hCC, 8'hCC, 8'hCC,
        8'hCD, 8'hCD, 8'hCE, 8'hCE, 8'hCF, 8'hCF, 8'hCF, 8'hD0,
        8'hD0, 8'hD1, 8'hD1, 8'hD1, 8'hD2, 8'hD2, 8'hD3, 8'hD3,
        8'hD4, 8'hD4, 8'hD4, 8'hD5, 8'hD5, 8'hD6, 8'hD6, 8'hD7,
        8'hD7, 8'hD7, 8'hD8, 8'hD8, 8'hD9, 8'hD9, 8'hDA, 8'hDA,
        8'hDA, 8'hDB, 8'hDB, 8'hDC, 8'hDC, 8'hDD, 8'hDD, 8'hDE,
        8'hDE, 8'hDE, 8'hDF, 8'hDF, 8'hE0, 8'hE0, 8'hE1, 8'hE1,
        8'hE2, 8'hE2, 8'hE2, 8'hE3, 8'hE3, 8'hE4, 8'hE4, 8'hE5,
        8'hE5, 8'hE6, 8'hE6, 8'hE7, 8'hE7, 8'hE8, 8'hE8, 8'hE8,
        8'hE9, 8'hE9, 8'hEA, 8'hEA, 8'hEB, 8'hEB, 8'hEC, 8'hEC,
        8'hED, 8'hED, 8'hEE, 8'hEE, 8'hEF, 8'hEF, 8'hEF, 8'hF0,
        8'hF0, 8'hF1, 8'hF1, 8'hF2, 8'hF2, 8'hF3, 8'hF3, 8'hF4,
        8'hF4, 8'hF5, 8'hF5, 8'hF6, 8'hF6, 8'hF7, 8'hF7, 8'hF8,
        8'hF8, 8'hF9, 8'hF9, 8'hFA, 8'hFA, 8'hFB, 8'hFB, 8'hFC,
        8'hFC, 8'hFD, 8'hFD, 8'hFE, 8'hFE, 8'hFF, 8'hFF, 8'h00
    };
    // SiLU = x * sigmoid(x), same signed Q4/Q10 representation and rounding.
    localparam logic [7:0] SILU_Q4 [0:255] = '{
        8'h00, 8'h01, 8'h01, 8'h02, 8'h02, 8'h03, 8'h04, 8'h04,
        8'h05, 8'h06, 8'h07, 8'h07, 8'h08, 8'h09, 8'h0A, 8'h0B,
        8'h0C, 8'h0D, 8'h0E, 8'h0F, 8'h10, 8'h11, 8'h12, 8'h13,
        8'h14, 8'h15, 8'h16, 8'h17, 8'h18, 8'h19, 8'h1A, 8'h1B,
        8'h1C, 8'h1D, 8'h1E, 8'h1F, 8'h21, 8'h22, 8'h23, 8'h24,
        8'h25, 8'h26, 8'h27, 8'h28, 8'h29, 8'h2A, 8'h2C, 8'h2D,
        8'h2E, 8'h2F, 8'h30, 8'h31, 8'h32, 8'h33, 8'h34, 8'h35,
        8'h36, 8'h37, 8'h38, 8'h3A, 8'h3B, 8'h3C, 8'h3D, 8'h3E,
        8'h3F, 8'h40, 8'h41, 8'h42, 8'h43, 8'h44, 8'h45, 8'h46,
        8'h47, 8'h48, 8'h49, 8'h4A, 8'h4B, 8'h4C, 8'h4D, 8'h4E,
        8'h4F, 8'h50, 8'h52, 8'h53, 8'h54, 8'h55, 8'h56, 8'h57,
        8'h58, 8'h59, 8'h5A, 8'h5B, 8'h5C, 8'h5D, 8'h5E, 8'h5F,
        8'h60, 8'h61, 8'h62, 8'h63, 8'h64, 8'h65, 8'h66, 8'h67,
        8'h68, 8'h69, 8'h6A, 8'h6B, 8'h6C, 8'h6D, 8'h6E, 8'h6F,
        8'h70, 8'h71, 8'h72, 8'h73, 8'h74, 8'h75, 8'h76, 8'h77,
        8'h78, 8'h79, 8'h7A, 8'h7B, 8'h7C, 8'h7D, 8'h7E, 8'h7F,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
        8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'hFF,
        8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF,
        8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF,
        8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFE, 8'hFE,
        8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE, 8'hFE,
        8'hFE, 8'hFE, 8'hFE, 8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD,
        8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFD, 8'hFC, 8'hFC, 8'hFC,
        8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC,
        8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC,
        8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFC, 8'hFD, 8'hFD,
        8'hFD, 8'hFD, 8'hFE, 8'hFE, 8'hFE, 8'hFF, 8'hFF, 8'h00
    };
    localparam logic [7:0] SILU_Q10 [0:255] = '{
        8'h00, 8'h01, 8'h01, 8'h02, 8'h02, 8'h03, 8'h03, 8'h04,
        8'h04, 8'h05, 8'h05, 8'h06, 8'h06, 8'h07, 8'h07, 8'h08,
        8'h08, 8'h09, 8'h09, 8'h0A, 8'h0A, 8'h0B, 8'h0B, 8'h0C,
        8'h0C, 8'h0D, 8'h0D, 8'h0E, 8'h0E, 8'h0F, 8'h0F, 8'h10,
        8'h10, 8'h11, 8'h11, 8'h12, 8'h12, 8'h13, 8'h13, 8'h14,
        8'h14, 8'h15, 8'h15, 8'h16, 8'h16, 8'h17, 8'h18, 8'h18,
        8'h19, 8'h19, 8'h1A, 8'h1A, 8'h1B, 8'h1B, 8'h1C, 8'h1C,
        8'h1D, 8'h1D, 8'h1E, 8'h1E, 8'h1F, 8'h1F, 8'h20, 8'h20,
        8'h21, 8'h22, 8'h22, 8'h23, 8'h23, 8'h24, 8'h24, 8'h25,
        8'h25, 8'h26, 8'h26, 8'h27, 8'h27, 8'h28, 8'h28, 8'h29,
        8'h2A, 8'h2A, 8'h2B, 8'h2B, 8'h2C, 8'h2C, 8'h2D, 8'h2D,
        8'h2E, 8'h2E, 8'h2F, 8'h30, 8'h30, 8'h31, 8'h31, 8'h32,
        8'h32, 8'h33, 8'h33, 8'h34, 8'h34, 8'h35, 8'h36, 8'h36,
        8'h37, 8'h37, 8'h38, 8'h38, 8'h39, 8'h39, 8'h3A, 8'h3B,
        8'h3B, 8'h3C, 8'h3C, 8'h3D, 8'h3D, 8'h3E, 8'h3E, 8'h3F,
        8'h40, 8'h40, 8'h41, 8'h41, 8'h42, 8'h42, 8'h43, 8'h43,
        8'hC4, 8'hC4, 8'hC5, 8'hC5, 8'hC6, 8'hC6, 8'hC7, 8'hC7,
        8'hC8, 8'hC8, 8'hC8, 8'hC9, 8'hC9, 8'hCA, 8'hCA, 8'hCB,
        8'hCB, 8'hCC, 8'hCC, 8'hCC, 8'hCD, 8'hCD, 8'hCE, 8'hCE,
        8'hCF, 8'hCF, 8'hD0, 8'hD0, 8'hD0, 8'hD1, 8'hD1, 8'hD2,
        8'hD2, 8'hD3, 8'hD3, 8'hD4, 8'hD4, 8'hD5, 8'hD5, 8'hD5,
        8'hD6, 8'hD6, 8'hD7, 8'hD7, 8'hD8, 8'hD8, 8'hD9, 8'hD9,
        8'hDA, 8'hDA, 8'hDA, 8'hDB, 8'hDB, 8'hDC, 8'hDC, 8'hDD,
        8'hDD, 8'hDE, 8'hDE, 8'hDF, 8'hDF, 8'hE0, 8'hE0, 8'hE1,
        8'hE1, 8'hE1, 8'hE2, 8'hE2, 8'hE3, 8'hE3, 8'hE4, 8'hE4,
        8'hE5, 8'hE5, 8'hE6, 8'hE6, 8'hE7, 8'hE7, 8'hE8, 8'hE8,
        8'hE9, 8'hE9, 8'hEA, 8'hEA, 8'hEA, 8'hEB, 8'hEB, 8'hEC,
        8'hEC, 8'hED, 8'hED, 8'hEE, 8'hEE, 8'hEF, 8'hEF, 8'hF0,
        8'hF0, 8'hF1, 8'hF1, 8'hF2, 8'hF2, 8'hF3, 8'hF3, 8'hF4,
        8'hF4, 8'hF5, 8'hF5, 8'hF6, 8'hF6, 8'hF7, 8'hF7, 8'hF8,
        8'hF8, 8'hF9, 8'hF9, 8'hFA, 8'hFA, 8'hFB, 8'hFB, 8'hFC,
        8'hFC, 8'hFD, 8'hFD, 8'hFE, 8'hFE, 8'hFF, 8'hFF, 8'h00
    };
    logic high_hold, silu_hold;
    localparam int COUNT_WIDTH = $clog2(MAX_ELEMENTS+1);
    logic [COUNT_WIDTH-1:0] remaining;
    // One accepted sample per cycle. The final output and done pulse are
    // visible together, including for a single-element operation.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            remaining <= '0;
            high_hold <= 1'b0; silu_hold <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            out_valid <= 1'b0;
            data_out <= '0;
        end else begin
            done <= 1'b0;
            out_valid <= 1'b0;
            if (!busy && start) begin
                remaining <= num_elements;
                high_hold <= high_precision; silu_hold <= silu_mode;
                busy <= (num_elements != 0);
                done <= (num_elements == 0);
            end else if (busy && data_valid) begin
                data_out <= DATA_WIDTH'(silu_hold ? (high_hold ? SILU_Q10[8'(data_in)] : SILU_Q4[8'(data_in)]) : (high_hold ? LUT_Q10[8'(data_in)] : LUT[8'(data_in)]));
                out_valid <= 1'b1;
                remaining <= remaining - 1'b1;
                if (remaining == 1) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
