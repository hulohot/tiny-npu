// Physical 64 KiB main SRAM implementation for an open SKY130 feasibility run.
// 64/128/256-bit groups of 2/4/8 parallel 512x32 1RW1R OpenRAM
// macros, with 16/8/4 depth banks respectively. Capacity stays 64 KiB.
// No initialization file on silicon; software must populate memory via DMA.
// Port A supports read OR masked write, matching the SRAM-top arbiter.
// Port B independent read. Same-word concurrent read/write is unsupported by
// OpenRAM; the overlapped GEMM/DMA scheduler must exclude it.
`timescale 1ns/1ps
module sram_word_bank #(parameter INIT_FILE="", parameter WORD_BYTES=8) (
  input logic clk,
  input logic [15:0] addr_a,addr_b,
  input logic [WORD_BYTES*8-1:0] wdata_a,
  input logic [WORD_BYTES-1:0] wstrb_a,
  input logic re_a,re_b,
  output logic [7:0] rdata_a,rdata_b,
  output logic [WORD_BYTES*8-1:0] word_a,word_b
);
  localparam int LANE_BITS=$clog2(WORD_BYTES);
  localparam int BANK_SHIFT=9+LANE_BITS;
  localparam int BANKS=65536/(512*WORD_BYTES);
  localparam int BANK_BITS=$clog2(BANKS);
  wire [WORD_BYTES*8-1:0] q_a[0:BANKS-1], q_b[0:BANKS-1];
  wire write_a=|wstrb_a;
  logic [BANKS-1:0] select_a,select_b;
  logic [LANE_BITS-1:0] lane_a,lane_b;
  logic pending_a,pending_b;
  logic [7:0] held_a,live_a;
  logic [WORD_BYTES*8-1:0] held_b,live_b,held_word_a,live_word_a;
  // Legacy Port A consumers need one byte. Select its lane locally at each
  // bank before the global bank reduction, instead of distributing all
  // macro data bits to a shared wide mux. Decode bank select on request,
  // so the macro output path uses a parallel one-hot reduction.
  always_comb begin
    live_a='0;
    live_b='0;live_word_a='0;
    for(int b=0;b<BANKS;b++) begin
      live_a |= q_a[b][8*lane_a+:8] & {8{select_a[b]}};
      live_word_a |= q_a[b] & {WORD_BYTES*8{select_a[b]}};
      live_b |= q_b[b] & {WORD_BYTES*8{select_b[b]}};
    end
  end
  assign rdata_a=pending_a?live_a:held_a;
  assign word_a=pending_a?live_word_a:held_word_a;
  assign word_b=pending_b?live_b:held_b;
  assign rdata_b=word_b[8*lane_b+:8];
  always_ff @(posedge clk) begin
    // A read accepted at edge E becomes valid after the macro falling edge,
    // for consuming flops at E+1. Preserve it before the next macro access
    // invalidates the raw output. No extra consumer-visible cycle.
    if (pending_a) begin held_a<=live_a;held_word_a<=live_word_a;end
    if (pending_b) held_b<=live_b;
    pending_a<=re_a&&!write_a;
    pending_b<=re_b;
    if (re_a&&!write_a) begin select_a<=BANKS'(1)<<addr_a[15:BANK_SHIFT];lane_a<=addr_a[LANE_BITS-1:0];end
    if (re_b) begin select_b<=BANKS'(1)<<addr_b[15:BANK_SHIFT];lane_b<=addr_b[LANE_BITS-1:0];end
  end
  for(genvar b=0;b<BANKS;b++) begin: bank
    for(genvar h=0;h<WORD_BYTES/4;h++) begin: half
      sky130_sram_2kbyte_1rw1r_32x512_8 ram (
        .clk0(clk),.clk1(clk),
        .csb0(!(addr_a[15:BANK_SHIFT]==BANK_BITS'(b)&&(re_a||write_a))),
        .web0(!write_a),.wmask0(wstrb_a[h*4+:4]),
        .addr0(addr_a[BANK_SHIFT-1:LANE_BITS]),.din0(wdata_a[h*32+:32]),.dout0(q_a[b][h*32+:32]),
        .csb1(!(addr_b[15:BANK_SHIFT]==BANK_BITS'(b)&&re_b)),
        .addr1(addr_b[BANK_SHIFT-1:LANE_BITS]),.dout1(q_b[b][h*32+:32])
      );
    end
  end
endmodule
