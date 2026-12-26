// Adapts the streaming vector ALU to byte-addressed, synchronous dual-port SRAM.
// Conservative read/feed/write sequencing; no overlapping or ungranted requests.
`timescale 1ns/1ps

module vec_mem_engine #(
    parameter DATA_WIDTH = 8
)(
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic busy,
    output logic done,
    input  logic [2:0] operation,
    input logic mul_q4,
    input  logic [15:0] num_elements,
    input  logic [15:0] num_rows, src_stride, dst_stride,
    input  logic [DATA_WIDTH-1:0] immediate,
    input  logic [15:0] src_a_addr,
    input  logic [15:0] src_b_addr,
    input  logic [15:0] dst_addr,
    output logic [15:0] rd_addr,
    input  logic [DATA_WIDTH-1:0] rd_data,
    output logic rd_en,
    output logic [15:0] rd_addr_b,
    input  logic [DATA_WIDTH-1:0] rd_data_b,
    output logic rd_en_b,
    output logic [15:0] wr_addr,
    output logic [DATA_WIDTH-1:0] wr_data,
    output logic wr_en
);
    typedef enum logic [3:0] {
        IDLE, START_ALU, READ_SRAM, FEED_ALU, WRITE_SRAM, WAIT_ALU, COMPLETE, COPY2D_CAPTURE, COPY2D_WRITE, CAPTURE_ALU
    } state_t;
    state_t state;
    logic [15:0] a_base, b_base, dst_base, count, index;
    logic [2:0] op;
    logic q4_hold;
    logic [15:0] rows_left, a_stride, d_stride;
    logic copy2d, copy_direct;
    assign copy2d = op == 3'b111;
    assign copy_direct = copy2d || op == 3'b110;
    logic [DATA_WIDTH-1:0] imm, alu_out, copy_byte, operand_a, operand_b;
    logic alu_busy, alu_done, alu_out_valid;
    logic binary_op;

    assign busy = (state != IDLE);
    assign done = (state == COMPLETE);
    assign binary_op = (op == 3'b001 || op == 3'b010 ||
                        op == 3'b011 || op == 3'b101);
    assign rd_addr = a_base + index;
    assign rd_addr_b = b_base + index;
    assign wr_addr = dst_base + index;
    assign rd_en = (state == READ_SRAM);
    assign rd_en_b = rd_en && binary_op;
    assign wr_data = copy_direct ? copy_byte : alu_out;
    assign wr_en = ((state == WRITE_SRAM) && alu_out_valid) || state == COPY2D_WRITE;

    // Use the entire 16-bit instruction count; 4096 must not truncate to zero.
    vec_engine #(.DATA_WIDTH(DATA_WIDTH), .MAX_ELEMENTS(65536)) alu (
        .clk(clk), .rst_n(rst_n),
        .start(state == START_ALU), .busy(alu_busy), .done(alu_done),
        .operation(op), .mul_q4(q4_hold), .num_elements(count), .immediate(imm),
        .data_a_in(operand_a), .data_a_valid(state == FEED_ALU),
        .data_b_in(operand_b), .data_b_valid(state == FEED_ALU && binary_op),
        .data_out(alu_out), .out_valid(alu_out_valid)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            a_base <= '0;
            b_base <= '0;
            dst_base <= '0;
            count <= '0;
            rows_left <= '0; a_stride <= '0; d_stride <= '0;
            index <= '0;
            op <= '0; q4_hold <= 1'b0;
            imm <= '0;
            copy_byte <= '0;
            operand_a <= '0; operand_b <= '0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    a_base <= src_a_addr;
                    b_base <= src_b_addr;
                    dst_base <= dst_addr;
                    count <= num_elements;
                    op <= operation; q4_hold <= mul_q4;
                    imm <= immediate;
                    index <= '0;
                    rows_left <= num_rows;
                    a_stride <= src_stride;
                    d_stride <= dst_stride;
                    if (num_elements == 0 || (operation == 3'b111 && num_rows == 0))
                        state <= COMPLETE;
                    else state <= (operation == 3'b111 || operation == 3'b110) ? READ_SRAM : START_ALU;
                end
                START_ALU: state <= READ_SRAM;
                // The SRAM samples addresses at this edge; data is valid
                // during the following capture cycle. Register both byte
                // operands before the arithmetic, so the macro's falling
                // edge does not have to reach an ALU result register.
                READ_SRAM: state <= copy_direct ? COPY2D_CAPTURE : CAPTURE_ALU;
                CAPTURE_ALU: begin
                    operand_a <= rd_data;
                    if (binary_op) operand_b <= rd_data_b;
                    state <= FEED_ALU;
                end
                // Register the accepted byte before issuing the write, avoiding
                // a macro-falling-edge to macro-rising-edge combinational path.
                COPY2D_CAPTURE: begin
                    copy_byte <= rd_data;
                    state <= COPY2D_WRITE;
                end
                // Commit the captured byte to the destination.
                // Row strides are in bytes; linear COPY uses the same
                // direct byte capture and commits before advancing.
                COPY2D_WRITE: begin
                    if (index == count - 16'd1) begin
                        if (!copy2d || rows_left == 16'd1) state <= COMPLETE;
                        else begin
                            rows_left <= rows_left - 16'd1;
                            index <= '0;
                            a_base <= a_base + a_stride;
                            dst_base <= dst_base + d_stride;
                            state <= READ_SRAM;
                        end
                    end else begin
                        index <= index + 16'd1;
                        state <= READ_SRAM;
                    end
                end
                FEED_ALU: state <= WRITE_SRAM;
                WRITE_SRAM: if (alu_out_valid) begin
                    if (index == count - 16'd1) state <= WAIT_ALU;
                    else begin
                        index <= index + 16'd1;
                        state <= READ_SRAM;
                    end
                end
                // The final write is committed before completion is visible.
                WAIT_ALU: if (alu_done || !alu_busy) state <= COMPLETE;
                COMPLETE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
