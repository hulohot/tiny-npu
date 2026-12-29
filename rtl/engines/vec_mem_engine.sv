// Adapts the streaming vector ALU to byte-addressed, synchronous dual-port SRAM.
// Conservative read/feed/write sequencing; no overlapping or ungranted requests.
`timescale 1ns/1ps

module vec_mem_engine #(
    parameter DATA_WIDTH = 8,
    parameter WORD_BYTES = 8
)(
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    output logic busy,
    output logic done,
    input  logic [2:0] operation,
    input logic [2:0] precision_op,
    // Match the signed consumer port directly: Yosys 0.52 asserts on
    // a whole-wire $signed cast in a cell connection after sv2v.
    input logic signed [7:0] precision_frac_a,
    input logic [2:0] combine_select,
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
    output logic wr_en,
    input logic [WORD_BYTES*8-1:0] rd_word_a,rd_word_b,
    output logic [WORD_BYTES*8-1:0] wr_word,
    output logic wr_word_en
);
    typedef enum logic [4:0] {
        IDLE, START_ALU, READ_SRAM, FEED_ALU, WRITE_SRAM, WAIT_ALU, COMPLETE, COPY2D_CAPTURE, COPY2D_WRITE, CAPTURE_ALU, COMB_READ, COMB_CAPTURE, COMB_ACCUM, COMB_SCALE, COMB_FORMAT, COMB_WRITE, PRECISION, COMB_WINNER_WRITE, UNPACK_READ, UNPACK_CAPTURE, UNPACK_WRITE
    } state_t;
    state_t state;
    logic [15:0] a_base, b_base, dst_base, count, index;
    logic [2:0] op;
    logic q4_hold;
    logic [15:0] rows_left, a_stride, d_stride;
    logic copy2d, copy_direct, combine;
    // Balanced signed byte decomposition: HH*65536+(HL+LH)*256+LL.
    // Four signed INT32 partial planes share one SRAM byte read port.
    logic [1:0] comb_plane, comb_byte;
    logic [3:0] comb_outbyte;
    logic comb_select_hold,comb_last_hold,comb_best_valid;
    logic [31:0] comb_token_base,comb_current_token,comb_best_token;
    logic signed [63:0] comb_best_score;
    logic [95:0] comb_winner;
    assign comb_current_token=comb_token_base+32'(index);
    assign comb_winner={comb_best_score,comb_best_token};
    logic [31:0] comb_part;
    logic signed [47:0] comb_sum, comb_term;
    logic signed [63:0] comb_product, comb_result;
    logic [15:0] comb_scale_shift;
    logic signed [63:0] comb_rounded;
    assign combine = op == 3'b100;
    always_comb begin
        comb_term = {{16{comb_part[31]}},comb_part};
        case (comb_plane)
            2'd0: comb_term = comb_term <<< 16;
            2'd1, 2'd2: comb_term = comb_term <<< 8;
            default: ;
        endcase
        comb_rounded = comb_product;
        if (comb_scale_shift[7:0] >= 8'd63) comb_rounded = '0;
        else if (comb_scale_shift[7:0] != 0)
            comb_rounded = (comb_product + (64'sd1 <<< (comb_scale_shift[7:0]-8'd1))) >>> comb_scale_shift[7:0];
    end
    assign copy2d = op == 3'b111;
    assign copy_direct = copy2d || op == 3'b110;
    logic [DATA_WIDTH-1:0] imm, alu_out, copy_byte, operand_a, operand_b;
    logic alu_busy, alu_done, alu_out_valid;
    logic binary_op;
    logic precision_start,precision_busy,precision_done;
    logic [7:0] unpack_value;
    logic [3:0] unpack_nibble;
    logic unpack_read,unpack_write,unpack_word;
    localparam int LANE_BITS=$clog2(WORD_BYTES);
    logic [15:0] unpack_start,unpack_packed_addr;
    logic [LANE_BITS-1:0] unpack_lane;
    logic [WORD_BYTES*8-1:0] unpack_word_value;
    logic [WORD_BYTES*4-1:0] unpack_half;
    assign unpack_half=unpack_lane[LANE_BITS-1] ? rd_word_a[WORD_BYTES*4+:WORD_BYTES*4] : rd_word_a[0+:WORD_BYTES*4];
    assign unpack_word=(a_base[LANE_BITS-1:0]==0 && b_base[LANE_BITS-1:0]==0 &&
        index>=16'(WORD_BYTES-1) && index[LANE_BITS-1:0]==LANE_BITS'(WORD_BYTES-1));
    assign unpack_start=unpack_word ? index-16'(WORD_BYTES-1) : index;
    assign unpack_packed_addr=a_base+(unpack_start>>1);
    assign unpack_lane=unpack_packed_addr[LANE_BITS-1:0];
    assign wr_word=unpack_word_value;
    assign wr_word_en=unpack_write&&unpack_word;
    assign unpack_read=state==UNPACK_READ;assign unpack_write=state==UNPACK_WRITE;
    assign unpack_nibble=index[0] ? rd_data[7:4] : rd_data[3:0];
    logic [15:0] precision_rd,precision_rd_b,precision_wr;
    logic precision_rd_en,precision_rd_en_b,precision_wr_en;
    logic [DATA_WIDTH-1:0] precision_data;
    assign precision_start=state==IDLE && start && precision_op!=0 && precision_op!=5;
    vec_precision_mem_engine #(.DATA_WIDTH(DATA_WIDTH)) precision (
        .clk(clk),.rst_n(rst_n),.start(precision_start),.operation(precision_op),
        .frac_a(precision_frac_a),.frac_b($signed(src_stride[7:0])),.frac_y($signed(dst_stride[7:0])),
        .count(num_elements),.src_a(src_a_addr),.src_b(src_b_addr),.dst(dst_addr),.busy(precision_busy),.done(precision_done),
        .rd_addr(precision_rd),.rd_addr_b(precision_rd_b),.rd_en(precision_rd_en),.rd_en_b(precision_rd_en_b),
        .rd_data(rd_data),.rd_data_b(rd_data_b),.wr_addr(precision_wr),.wr_data(precision_data),.wr_en(precision_wr_en)
    );

    assign busy = (state != IDLE);
    assign done = (state == COMPLETE);
    assign binary_op = (op == 3'b001 || op == 3'b010 ||
                        op == 3'b011 || op == 3'b101);
    assign rd_addr = unpack_read ? unpack_packed_addr : state==PRECISION ? precision_rd : combine ? a_base + (16'(comb_plane) * a_stride) + (index << 2) + 16'(comb_byte) : a_base + index;
    assign rd_addr_b = unpack_read ? b_base+unpack_start : state==PRECISION ? precision_rd_b : b_base + index;
    assign wr_addr = unpack_write ? dst_base+unpack_start : state==PRECISION ? precision_wr : state==COMB_WINNER_WRITE ? dst_base+16'(comb_outbyte) : combine ? dst_base + (index << (q4_hold ? 1 : 3)) + 16'(comb_outbyte) : dst_base + index;
    assign rd_en = unpack_read || (state==PRECISION ? precision_rd_en : (state == READ_SRAM || state == COMB_READ));
    assign rd_en_b = unpack_read || (state==PRECISION ? precision_rd_en_b : rd_en && binary_op);
    assign wr_data = unpack_write ? unpack_value : state==PRECISION ? precision_data : state==COMB_WINNER_WRITE ? comb_winner[8*comb_outbyte +: 8] : combine ? comb_result[8*comb_outbyte[2:0] +: 8] : (copy_direct ? copy_byte : alu_out);
    assign wr_en = unpack_write || (state==PRECISION ? precision_wr_en : ((state == WRITE_SRAM) && alu_out_valid) || state == COPY2D_WRITE || state == COMB_WRITE || state == COMB_WINNER_WRITE);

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
            comb_plane <= '0; comb_byte <= '0; comb_outbyte <= '0;
            comb_part <= '0; comb_sum <= '0; comb_product <= '0; comb_result <= '0; comb_scale_shift <= '0;
            comb_select_hold<=1'b0;comb_last_hold<=1'b0;comb_best_valid<=1'b0;
            comb_token_base<='0;comb_best_token<='0;comb_best_score<='0;unpack_value<='0;unpack_word_value<='0;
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
                    comb_scale_shift <= dst_stride;
                    comb_select_hold<=combine_select[2];comb_last_hold<=combine_select[1];
                    comb_token_base<={num_rows,dst_stride};
                    if(combine_select[2] && combine_select[0]) comb_best_valid<=1'b0;
                    comb_plane <= '0; comb_byte <= '0; comb_outbyte <= '0; comb_sum <= '0;
                    if (precision_op==5) begin
                        // Expand backward in the same high-plane slot; low
                        // plane remains disjoint and contributes the carry.
                        index<=num_elements-1'b1;
                        state<=num_elements!=0 && src_a_addr==dst_addr &&
                            32'(dst_addr)+32'(num_elements)<=65536 &&
                            32'(src_b_addr)+32'(num_elements)<=65536 &&
                            ((32'(dst_addr)+32'(num_elements)<=32'(src_b_addr)) ||
                             (32'(src_b_addr)+32'(num_elements)<=32'(dst_addr))) ? UNPACK_READ : COMPLETE;
                    end else if (precision_start) state <= PRECISION;
                    else if (num_elements == 0 || (operation == 3'b111 && num_rows == 0))
                        state <= COMPLETE;
                    else if (operation == 3'b100) state <= COMB_READ;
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
                COMB_READ: state <= COMB_CAPTURE;
                COMB_CAPTURE: begin
                    comb_part[8*comb_byte +: 8] <= rd_data;
                    if (comb_byte == 2'd3) begin
                        comb_byte <= '0; state <= COMB_ACCUM;
                    end else begin
                        comb_byte <= comb_byte + 2'd1; state <= COMB_READ;
                    end
                end
                COMB_ACCUM: begin
                    comb_sum <= comb_sum + comb_term;
                    if (comb_plane == 2'd3) state <= COMB_SCALE;
                    else begin
                        comb_plane <= comb_plane + 2'd1; state <= COMB_READ;
                    end
                end
                COMB_SCALE: begin
                    comb_product <= q4_hold
                        ? $signed(64'(comb_sum)) * $signed({1'b0,comb_scale_shift[15:8]})
                        : $signed(64'(comb_sum));
                    state <= COMB_FORMAT;
                end
                COMB_FORMAT: begin
                    if(comb_select_hold) begin
                        if(!comb_best_valid || comb_product>comb_best_score ||
                            (comb_product==comb_best_score && comb_current_token<comb_best_token)) begin
                            comb_best_valid<=1'b1;comb_best_score<=comb_product;comb_best_token<=comb_current_token;
                        end
                        if(index==count-16'd1) state<=comb_last_hold ? COMB_WINNER_WRITE : COMPLETE;
                        else begin
                            index<=index+16'd1;comb_plane<='0;comb_byte<='0;comb_sum<='0;
                            state<=COMB_READ;
                        end
                    end else begin
                    if (!q4_hold) comb_result <= comb_product;
                    else if (comb_rounded > 64'sd32767) comb_result <= 64'sd32767;
                    else if (comb_rounded < -64'sd32768) comb_result <= -64'sd32768;
                    else comb_result <= comb_rounded;
                    state <= COMB_WRITE;
                    end
                end
                COMB_WRITE: begin
                    if (comb_outbyte == (q4_hold ? 4'd1 : 4'd7)) begin
                        if (index == count-16'd1) state <= COMPLETE;
                        else begin
                            index <= index + 16'd1;
                            comb_plane <= '0; comb_byte <= '0; comb_outbyte <= '0; comb_sum <= '0;
                            state <= COMB_READ;
                        end
                    end else comb_outbyte <= comb_outbyte + 4'd1;
                end
                COMB_WINNER_WRITE: begin
                    if(comb_outbyte==4'd11) state<=COMPLETE;
                    else comb_outbyte<=comb_outbyte+4'd1;
                end
                UNPACK_READ: state<=UNPACK_CAPTURE;
                UNPACK_CAPTURE: begin
                    unpack_value<={{4{unpack_nibble[3]}},unpack_nibble}+8'(rd_data_b[7]);
                    if(unpack_word) begin
                        for(int lane=0;lane<WORD_BYTES;lane++) begin
                            unpack_word_value[8*lane+:8] <=
                                {{4{unpack_half[4*lane+3]}},
                                 unpack_half[4*lane+:4]} + 8'(rd_word_b[8*lane+7]);
                        end
                    end
                    state<=UNPACK_WRITE;
                end
                UNPACK_WRITE: begin
                    if(unpack_start==0) state<=COMPLETE;
                    else begin index<=unpack_start-1'b1;state<=UNPACK_READ;end
                end
                PRECISION: if(precision_busy && precision_done) state<=COMPLETE;
                COMPLETE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
