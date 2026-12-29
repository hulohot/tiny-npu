// Serial row-wise softmax adapter. M,N <= 16; exact src/dst alias safe.
`timescale 1ns/1ps
module softmax_mem_engine #(
    parameter DATA_WIDTH=8,
    parameter MAX_SEQ_LEN=16
)(
    input logic clk,rst_n,start,
    output logic busy,done,
    input logic [15:0] rows,cols,src_addr,dst_addr,
    input logic causal,precision_mode,
    // Match the signed consumer port directly: Yosys 0.52 asserts on
    // a whole-wire $signed cast in a cell connection after sv2v.
    input logic signed [7:0] precision_frac,
    input logic [15:0] visible_prefix,
    output logic [15:0] rd_addr,
    input logic [DATA_WIDTH-1:0] rd_data,
    output logic rd_en,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    localparam int CW=$clog2(MAX_SEQ_LEN+1);
    localparam int IW=$clog2(MAX_SEQ_LEN);
    typedef enum logic [2:0] {IDLE,START_ROW,READ,FEED,DRAIN,COMPLETE,PRECISION} state_t;
    state_t state;
    logic [15:0] remaining,width,src_base,dst_base,idx,out_idx;
    logic [IW-1:0] row;
    logic causal_hold,core_busy,core_done,core_valid;
    logic pstart,pbusy,pdone,pren,pwen;
    logic [15:0] praddr,pwaddr;
    logic [DATA_WIDTH-1:0] pdata,legacy_data;
    assign pstart=state==IDLE && start && precision_mode;
    softmax_precision_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) precision (
        .clk(clk),.rst_n(rst_n),.start(pstart),.busy(pbusy),.done(pdone),
        .rows(rows),.cols(cols),.src_addr(src_addr),.dst_addr(dst_addr),
        .frac(precision_frac),.visible_prefix(visible_prefix),.causal(causal),
        .rd_addr(praddr),.rd_data(rd_data),.rd_en(pren),.wr_addr(pwaddr),.wr_data(pdata),.wr_en(pwen)
    );
    assign wr_data=state==PRECISION ? pdata : legacy_data;
    assign busy=state!=IDLE;
    assign done=state==COMPLETE;
    assign rd_addr=state==PRECISION ? praddr : src_base+idx;assign rd_en=state==PRECISION ? pren : state==READ;
    assign wr_addr=state==PRECISION ? pwaddr : dst_base+out_idx;assign wr_en=state==PRECISION ? pwen : state==DRAIN && core_valid;
    softmax_engine #(.DATA_WIDTH(DATA_WIDTH),.MAX_SEQ_LEN(MAX_SEQ_LEN)) core(
        .clk(clk),.rst_n(rst_n),.start(state==START_ROW),.busy(core_busy),.done(core_done),
        .seq_len(CW'(width)),.causal_mask(causal_hold),.row_in(row),
        .data_in(rd_data),.data_valid(state==FEED),.data_out(legacy_data),.out_valid(core_valid)
    );
    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            state<=IDLE;remaining<='0;width<='0;src_base<='0;dst_base<='0;
            idx<='0;out_idx<='0;row<='0;causal_hold<=1'b0;
        end else begin
            case(state)
                IDLE:if(start) begin
                    remaining<=rows;width<=cols;src_base<=src_addr;dst_base<=dst_addr;
                    row<='0;causal_hold<=causal;
                    state<=pstart ? PRECISION : rows==0||cols==0||rows>16'(MAX_SEQ_LEN)||cols>16'(MAX_SEQ_LEN)?COMPLETE:START_ROW;
                end
                START_ROW:begin idx<='0;out_idx<='0;state<=READ;end
                READ:state<=FEED;
                FEED:if(idx==width-1'b1) state<=DRAIN;
                     else begin idx<=idx+1'b1;state<=READ;end
                DRAIN:if(core_valid)begin
                    if(core_done&&!core_busy)begin
                        if(remaining==1) state<=COMPLETE;
                        else begin
                            remaining<=remaining-1'b1;row<=row+1'b1;
                            src_base<=src_base+width;dst_base<=dst_base+width;state<=START_ROW;
                        end
                    end else out_idx<=out_idx+1'b1;
                end
                PRECISION:if(pbusy&&pdone) state<=COMPLETE;
                COMPLETE:state<=IDLE;
                default:state<=IDLE;
            endcase
        end
    end
endmodule
