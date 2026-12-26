// Serial SRAM adapter for GELU. Controller dispatch prevents concurrent
// SRAM access. Read -> feed -> write completes before the next element.
`timescale 1ns/1ps
module gelu_mem_engine #(
    parameter DATA_WIDTH = 8
)(
    input logic clk, rst_n, start,
    input logic high_precision, silu_mode,
    output logic busy, done,
    input logic [15:0] num_elements, src_addr, dst_addr,
    output logic [15:0] rd_addr,
    input logic [DATA_WIDTH-1:0] rd_data,
    output logic rd_en,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    typedef enum logic [2:0] {IDLE, START_ALU, READ_SRAM, FEED_ALU, WRITE_SRAM, COMPLETE} state_t;
    state_t state;
    logic [15:0] src_base, dst_base, count, index;
    logic alu_busy, alu_done, alu_valid;
    logic high_hold, silu_hold;
    assign busy = state != IDLE;
    assign done = state == COMPLETE;
    assign rd_addr = src_base + index;
    assign wr_addr = dst_base + index;
    assign rd_en = state == READ_SRAM;
    assign wr_en = state == WRITE_SRAM && alu_valid;
    gelu_engine #(.DATA_WIDTH(DATA_WIDTH), .MAX_ELEMENTS(65535)) alu (
        .clk(clk), .rst_n(rst_n), .start(state == START_ALU),
        .busy(alu_busy), .done(alu_done), .num_elements(count), .high_precision(high_hold), .silu_mode(silu_hold),
        .data_in(rd_data), .data_valid(state == FEED_ALU),
        .data_out(wr_data), .out_valid(alu_valid)
    );
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            src_base <= '0;
            dst_base <= '0;
            count <= '0;
            index <= '0;
            high_hold <= 1'b0; silu_hold <= 1'b0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    src_base <= src_addr;
                    dst_base <= dst_addr;
                    count <= num_elements;
                    high_hold <= high_precision; silu_hold <= silu_mode;
                    index <= '0;
                    state <= num_elements == 0 ? COMPLETE : START_ALU;
                end
                START_ALU: state <= READ_SRAM;
                READ_SRAM: state <= FEED_ALU;
                FEED_ALU: state <= WRITE_SRAM;
                WRITE_SRAM: if (alu_valid) begin
                    if (alu_done && !alu_busy) state <= COMPLETE;
                    else begin
                        index <= index + 1'b1;
                        state <= READ_SRAM;
                    end
                end
                COMPLETE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
