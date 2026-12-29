`timescale 1ns/1ps
module bank_tb #(parameter WORD_BYTES=8);
 localparam int LANE_BITS=$clog2(WORD_BYTES);
 localparam int BANKS=65536/(512*WORD_BYTES);
 localparam int BANK_BYTES=512*WORD_BYTES;
 localparam logic [WORD_BYTES-1:0] FULL_MASK='1;
 logic clk=0;
 always #20 clk=~clk;
 logic [15:0] addr_a=0,addr_b=0;
 logic [WORD_BYTES*8-1:0] wdata_a=0;
 logic [WORD_BYTES-1:0] wstrb_a=0;
 logic re_a=0,re_b=0;
 logic [7:0] rdata_a,rdata_b;
 logic [WORD_BYTES*8-1:0] word_a,word_b;
 sram_word_bank #(.WORD_BYTES(WORD_BYTES)) dut(.*);
 logic [WORD_BYTES*8-1:0] expected[0:65536/WORD_BYTES-1];
 logic [WORD_BYTES*8-1:0] previous_a,previous_b;
 logic [LANE_BITS-1:0] lane_a,lane_b;
 logic known_a=0,known_b=0;
 integer checks=0;
 task automatic cycle(input logic [15:0] a,b,input logic ra,rb,
     input logic [WORD_BYTES-1:0] mask,input logic [WORD_BYTES*8-1:0] data);
   // Drive 5 ns after the edge that consumes the last transaction.
   @(posedge clk); #5;
   addr_a=a;addr_b=b;re_a=ra;re_b=rb;wstrb_a=mask;wdata_a=data;
   if(ra && mask!=0) $fatal(1,"invalid simultaneous RW on port A");
   if(rb && mask!=0 && a[15:LANE_BITS]==b[15:LANE_BITS]) $fatal(1,"invalid same-word collision");
   if(ra) begin previous_a=expected[a[15:LANE_BITS]];lane_a=a[LANE_BITS-1:0];known_a=1;end
   if(rb) begin previous_b=expected[b[15:LANE_BITS]];lane_b=b[LANE_BITS-1:0];known_b=1;end
   for(int i=0;i<WORD_BYTES;i++) if(mask[i]) expected[a[15:LANE_BITS]][8*i+:8]=data[8*i+:8];
   @(posedge clk); @(negedge clk); #12;
   if(known_a) begin
     if(rdata_a!==previous_a[8*lane_a+:8] || word_a!==previous_a) $fatal(1,"A mismatch a=%h expected=%h actual=%h",a,previous_a[8*lane_a+:8],rdata_a);
     checks++;
   end
   if(known_b) begin
     if(rdata_b!==previous_b[8*lane_b+:8] || word_b!==previous_b)
      $fatal(1,"B mismatch b=%h expected=%h actual=%h",b,previous_b,word_b);
     checks++;
   end
   // Avoid replaying writes between checks; preserve accepted read until E+1.
   @(posedge clk); #5; re_a=0;re_b=0;wstrb_a=0;
 endtask
 // Back-to-back read requests and overlapping writes without idle cycles.
 // Sample before driving the next transaction; prior request was sampled
 // by the macro on the immediately preceding rising edge.
 task automatic stream(input logic [15:0] a,b,input logic ra,rb,
     input logic [WORD_BYTES-1:0] mask,input logic [WORD_BYTES*8-1:0] data);
   @(negedge clk); #12;
   if(known_a) begin
     if(rdata_a!==previous_a[8*lane_a+:8] || word_a!==previous_a) $fatal(1,"stream A mismatch");
     checks++;
   end
   if(known_b) begin
     if(rdata_b!==previous_b[8*lane_b+:8] || word_b!==previous_b)
       $fatal(1,"stream B mismatch");
     checks++;
   end
   addr_a=a;addr_b=b;re_a=ra;re_b=rb;wstrb_a=mask;wdata_a=data;
   if(ra && mask!=0) $fatal(1,"invalid simultaneous RW on port A");
   if(rb && mask!=0 && a[15:LANE_BITS]==b[15:LANE_BITS]) $fatal(1,"invalid same-word collision");
   if(ra) begin previous_a=expected[a[15:LANE_BITS]];lane_a=a[LANE_BITS-1:0];known_a=1;end
   if(rb) begin previous_b=expected[b[15:LANE_BITS]];lane_b=b[LANE_BITS-1:0];known_b=1;end
   for(int i=0;i<WORD_BYTES;i++) if(mask[i]) expected[a[15:LANE_BITS]][8*i+:8]=data[8*i+:8];
 endtask
 initial begin
   repeat(2) @(posedge clk);
   for(int bank=0;bank<BANKS;bank++) begin
     cycle(16'(bank*BANK_BYTES),0,0,0,FULL_MASK,{(WORD_BYTES/8){64'h0123456789abcdef}} ^ (WORD_BYTES*8)'(bank));
     cycle(16'(bank*BANK_BYTES+BANK_BYTES-WORD_BYTES),0,0,0,FULL_MASK,{(WORD_BYTES/8){64'hf0e1d2c3b4a59687}} ^ (WORD_BYTES*8)'(bank));
   end
   for(int bank=0;bank<BANKS;bank++) begin
     for(int lane=0;lane<WORD_BYTES;lane++) begin
       cycle(16'(bank*BANK_BYTES+lane),16'(bank*BANK_BYTES+BANK_BYTES-WORD_BYTES+lane),1,1,0,0);
       cycle(16'(bank*BANK_BYTES),16'(bank*BANK_BYTES+BANK_BYTES-WORD_BYTES+lane),0,1,WORD_BYTES'(1)<<lane,{(WORD_BYTES/8){64'hfedcba9876543210}});
       cycle(16'(bank*BANK_BYTES+lane),16'(bank*BANK_BYTES+lane),1,1,0,0);
       cycle(0,0,0,0,0,0);
     end
   end
   for(int i=0;i<512;i++) begin
     if(i%3==0)
       stream(16'((i%BANKS)*BANK_BYTES),16'((i%BANKS)*BANK_BYTES+BANK_BYTES-WORD_BYTES+i%WORD_BYTES),0,1,WORD_BYTES'(1)<<(i%WORD_BYTES),{(WORD_BYTES/8){64'hcafef00d01234567}}^(WORD_BYTES*8)'(i));
     else
       stream(16'((i%BANKS)*BANK_BYTES+i%WORD_BYTES),16'(((i+7)%BANKS)*BANK_BYTES+BANK_BYTES-WORD_BYTES+i%WORD_BYTES),1,1,0,0);
   end
   stream(0,0,0,0,0,0);
   stream(0,0,0,0,0,0);
   $display("PASS: %0d sampled and held byte/word checks across all 32 real macro instances (%0d-bit words)",checks,WORD_BYTES*8);
   $finish;
 end
endmodule
