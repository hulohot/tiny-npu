// Physical 64 KiB main SRAM implementation for an open SKY130 feasibility run.
// 16 depth banks, each two 512x32 1RW1R OpenRAM macros in parallel.
// No initialization file on silicon; software must populate memory via DMA.
// Port A supports read OR masked write, matching the SRAM-top arbiter.
// Port B independent read. Same-word concurrent read/write is unsupported by
// OpenRAM; the overlapped GEMM/DMA scheduler must exclude it.
`timescale 1ns/1ps
module sram_word_bank #(parameter INIT_FILE="") (
  input logic clk,
  input logic [15:0] addr_a,addr_b,
  input logic [63:0] wdata_a,
  input logic [7:0] wstrb_a,
  input logic re_a,re_b,
  output logic [7:0] rdata_a,rdata_b,
  output logic [63:0] word_b
);
  wire [63:0] q_a[0:15], q_b[0:15];
  wire write_a=|wstrb_a;
  logic [15:0] select_a,select_b;
  logic [2:0] lane_a,lane_b;
  logic pending_a,pending_b;
  logic [7:0] held_a,live_a;
  logic [63:0] held_b,live_b;
  // Port A consumers only need one byte. Select its lane locally at each
  // 4 KiB bank before the global bank reduction, instead of distributing
  // 16 x 64 data bits to a shared wide mux. Decode bank select on request,
  // so the macro output path uses a parallel one-hot reduction.
  always_comb begin
    live_a='0;
    live_b='0;
    for(int b=0;b<16;b++) begin
      live_a |= q_a[b][8*lane_a+:8] & {8{select_a[b]}};
      live_b |= q_b[b] & {64{select_b[b]}};
    end
  end
  assign rdata_a=pending_a?live_a:held_a;
  assign word_b=pending_b?live_b:held_b;
  assign rdata_b=word_b[8*lane_b+:8];
  always_ff @(posedge clk) begin
    // A read accepted at edge E becomes valid after the macro falling edge,
    // for consuming flops at E+1. Preserve it before the next macro access
    // invalidates the raw output. No extra consumer-visible cycle.
    if (pending_a) held_a<=live_a;
    if (pending_b) held_b<=live_b;
    pending_a<=re_a&&!write_a;
    pending_b<=re_b;
    if (re_a&&!write_a) begin select_a<=16'b1<<addr_a[15:12];lane_a<=addr_a[2:0];end
    if (re_b) begin select_b<=16'b1<<addr_b[15:12];lane_b<=addr_b[2:0];end
  end
  for(genvar b=0;b<16;b++) begin: bank
    for(genvar h=0;h<2;h++) begin: half
      sky130_sram_2kbyte_1rw1r_32x512_8 ram (
        .clk0(clk),.clk1(clk),
        .csb0(!(addr_a[15:12]==4'(b)&&(re_a||write_a))),
        .web0(!write_a),.wmask0(wstrb_a[h*4+:4]),
        .addr0(addr_a[11:3]),.din0(wdata_a[h*32+:32]),.dout0(q_a[b][h*32+:32]),
        .csb1(!(addr_b[15:12]==4'(b)&&re_b)),
        .addr1(addr_b[11:3]),.dout1(q_b[b][h*32+:32])
      );
    end
  end
endmodule
