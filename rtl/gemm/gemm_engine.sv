// GEMM Engine with Tiling Support
// Wraps systolic array with control logic for arbitrary matrix sizes

`timescale 1ns/1ps

module gemm_engine #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter ARRAY_SIZE = 16,
    parameter SRAM_ADDR_WIDTH = 16
)(
    input  logic                      clk,
    input  logic                      rst_n,
    
    // Control interface
    input  logic                      start,
    output logic                      busy,
    output logic                      done,
    
    // Configuration registers (loaded before start)
    input  logic [SRAM_ADDR_WIDTH-1:0] src_a_addr,   // Activation matrix address in SRAM
    input  logic [SRAM_ADDR_WIDTH-1:0] src_b_addr,   // Weight matrix address in SRAM
    input  logic [SRAM_ADDR_WIDTH-1:0] dst_addr,     // Output address in SRAM
    input  logic [15:0]               dim_m,         // Rows of A and C
    input  logic [15:0]               dim_k,         // Cols of A, rows of B
    input  logic [15:0]               dim_n,         // Cols of B and C
    input  logic                      transpose_b,   // Transpose B matrix
    input  logic                      accumulate,    // Accumulate with existing output
    input  logic [7:0]                scale,         // Requantization scale
    input  logic [7:0]                shift,         // Requantization shift
    input  logic                      requant_en,    // Enable requantization
    
    // Raw, non-accumulating, single-row GEMM token reduction mode.
    input  logic                      select_token,
    input  logic                      select_first,
    input  logic                      select_last,
    input  logic [15:0]               token_base,

    // SRAM interface (read)
    output logic [SRAM_ADDR_WIDTH-1:0] sram_rd_addr,
    input  logic [DATA_WIDTH-1:0]      sram_rd_data,
    output logic                       sram_rd_en,
    
    // SRAM interface (write)
    output logic [SRAM_ADDR_WIDTH-1:0] sram_wr_addr,
    output logic [DATA_WIDTH-1:0]      sram_wr_data,
    output logic                       sram_wr_en,
    
    // Direct systolic array interface (for testing/debug)
    output logic                       array_load_weights,
    output logic [$clog2(ARRAY_SIZE)-1:0] array_weight_row,
    output logic [DATA_WIDTH-1:0]      array_weight_in [0:ARRAY_SIZE-1]
);

    // Functional tiled GEMM: byte-wide SRAM reads fill zero-padded tiles,
    // the weight-stationary array consumes the skewed activation stream,
    // and 32-bit tile partials are accumulated before writing C.
    localparam int IDX_W = $clog2(ARRAY_SIZE);
    localparam int TIME_W = $clog2(2*ARRAY_SIZE+1);
    localparam logic [IDX_W-1:0] LAST = IDX_W'(ARRAY_SIZE-1);

    typedef enum logic [3:0] {
        IDLE, TILE_INIT, B_REQ, B_CAPTURE, B_ROW,
        A_REQ, A_CAPTURE, ARRAY_START, ARRAY_FEED, ARRAY_COLLECT,
        PREV_REQ, PREV_CAPTURE, STORE_RESULT, DONE_STATE, STORE_TOKEN
    } state_t;
    state_t state;

    logic [15:0] m_dim, n_dim, k_dim, m_base, n_base, k_base;
    logic [SRAM_ADDR_WIDTH-1:0] a_base, b_base, c_base;
    logic transpose, add_previous, quantize;
    logic selecting, last_selection;
    logic best_valid;
    logic signed [ACC_WIDTH-1:0] best_score;
    logic [31:0] best_token;
    logic [15:0] token_offset;
    logic [31:0] candidate_token;
    assign candidate_token = {16'd0, token_offset} + 32'(global_n);
    logic [7:0] q_scale, q_shift;
    logic [IDX_W-1:0] row_idx, col_idx;
    logic [TIME_W-1:0] feed_cycle;
    logic [1:0] byte_idx;
    logic signed [ACC_WIDTH-1:0] previous, output_sum;

    logic [DATA_WIDTH-1:0] weight_row_buffer [0:ARRAY_SIZE-1];
    // Static activation and accumulation row banks. Local column
    // selects avoid flattening dynamic indices across the entire tile.
    logic [ARRAY_SIZE*DATA_WIDTH-1:0] a_row [0:ARRAY_SIZE-1];
    logic [ARRAY_SIZE*ACC_WIDTH-1:0] accum_row [0:ARRAY_SIZE-1];
    logic [ARRAY_SIZE*ACC_WIDTH-1:0] accum_column;
    logic signed [ACC_WIDTH-1:0] selected_accum;

    logic [16:0] global_m, global_n, global_k_row, global_k_col;
    logic valid_b, valid_a, last_a_col, last_a_row, last_c_col, last_c_row;
    logic more_m_tiles, more_n_tiles, more_k_tiles;
    logic [SRAM_ADDR_WIDTH-1:0] a_offset, b_offset, c_offset;
    logic [31:0] store_bits;

    assign global_m = {1'b0,m_base} + 17'(row_idx);
    assign global_n = {1'b0,n_base} + 17'(col_idx);
    assign global_k_row = {1'b0,k_base} + 17'(row_idx);
    assign global_k_col = {1'b0,k_base} + 17'(col_idx);
    assign valid_b = global_k_row < {1'b0,k_dim} && global_n < {1'b0,n_dim};
    assign valid_a = global_m < {1'b0,m_dim} && global_k_col < {1'b0,k_dim};
    assign more_m_tiles = {1'b0,m_base}+17'(ARRAY_SIZE) < {1'b0,m_dim};
    assign more_n_tiles = {1'b0,n_base}+17'(ARRAY_SIZE) < {1'b0,n_dim};
    assign more_k_tiles = {1'b0,k_base}+17'(ARRAY_SIZE) < {1'b0,k_dim};
    assign last_a_col = col_idx == LAST || global_k_col+17'd1 >= {1'b0,k_dim};
    assign last_a_row = row_idx == LAST || global_m+17'd1 >= {1'b0,m_dim};
    assign last_c_col = col_idx == LAST || global_n+17'd1 >= {1'b0,n_dim};
    assign last_c_row = row_idx == LAST || global_m+17'd1 >= {1'b0,m_dim};

    assign a_offset = SRAM_ADDR_WIDTH'(32'(global_m)*32'(k_dim) + 32'(global_k_col));
    assign b_offset = SRAM_ADDR_WIDTH'(transpose ?
        32'(global_n)*32'(k_dim) + 32'(global_k_row) :
        32'(global_k_row)*32'(n_dim) + 32'(global_n));
    assign c_offset = SRAM_ADDR_WIDTH'((32'(global_m)*32'(n_dim) + 32'(global_n)) *
                      (quantize ? 32'd1 : 32'd4));

    // Round-half-up, matching the Python golden reference for the INT8 path.
    // Widen before multiply; for shifts >= 63 every possible INT32*uint8
    // value rounds to zero. Raw output is signed INT32 little endian.
    function automatic logic [7:0] requantize(
        input logic signed [ACC_WIDTH-1:0] acc,
        input logic [7:0] multiplier, input logic [7:0] shift_amount
    );
        logic signed [63:0] scaled;
        begin
            scaled = 64'($signed(acc)) * $signed({1'b0,multiplier});
            if (shift_amount >= 8'd63) scaled = '0;
            else if (shift_amount != 0)
                scaled = (scaled + (64'sd1 <<< (shift_amount-8'd1))) >>> shift_amount;
            if (scaled > 64'sd127) requantize = 8'h7f;
            else if (scaled < -64'sd128) requantize = 8'h80;
            else requantize = scaled[7:0];
        end
    endfunction
    assign selected_accum = $signed(accum_column[row_idx*ACC_WIDTH +: ACC_WIDTH]);
    assign output_sum = selected_accum +
                        (add_previous ? previous : ACC_WIDTH'(0));
    assign store_bits = quantize ? {24'd0,requantize(output_sum,q_scale,q_shift)} :
                                   32'(output_sum);

    always_comb begin
        sram_rd_en = 1'b0;
        sram_rd_addr = '0;
        case (state)
            B_REQ: begin
                sram_rd_en = valid_b;
                sram_rd_addr = b_base + SRAM_ADDR_WIDTH'(b_offset);
            end
            B_CAPTURE: begin
                // Capture the previous byte while issuing the next column.
                // Transposed B advances by the stored row stride.
                sram_rd_en = valid_b && !last_c_col;
                sram_rd_addr = b_base + b_offset +
                               (transpose ? SRAM_ADDR_WIDTH'(k_dim) : SRAM_ADDR_WIDTH'(1));
            end
            A_REQ: begin
                sram_rd_en = valid_a;
                sram_rd_addr = a_base + SRAM_ADDR_WIDTH'(a_offset);
            end
            A_CAPTURE: begin
                // Within a row, A is contiguous. At the end of a row
                // return to A_REQ to prime the next row independently.
                sram_rd_en = valid_a && !last_a_col;
                sram_rd_addr = a_base + a_offset + SRAM_ADDR_WIDTH'(1);
            end
            PREV_REQ: begin
                sram_rd_en = 1'b1;
                sram_rd_addr = c_base + SRAM_ADDR_WIDTH'(c_offset) +
                               SRAM_ADDR_WIDTH'(byte_idx);
            end
            default: begin end
        endcase
    end
    assign sram_wr_en = (state == STORE_RESULT && !selecting) || state == STORE_TOKEN;
    assign sram_wr_addr = c_base + (state == STORE_TOKEN ? SRAM_ADDR_WIDTH'(0) : c_offset) + SRAM_ADDR_WIDTH'(byte_idx);
    assign sram_wr_data = DATA_WIDTH'(state == STORE_TOKEN ? best_token[8*byte_idx +: 8] : store_bits[8*byte_idx +: 8]);
    assign busy = (state != IDLE);
    assign done = (state == DONE_STATE);

    logic array_start, array_act_valid, array_result_valid, array_busy;
    logic [DATA_WIDTH-1:0] array_act_in [0:ARRAY_SIZE-1];
    logic [ACC_WIDTH-1:0] array_partial_in [0:ARRAY_SIZE-1];
    logic [ACC_WIDTH-1:0] array_result [0:ARRAY_SIZE-1];

    assign array_load_weights = (state == B_ROW);
    assign array_weight_row = row_idx;
    assign array_start = (state == ARRAY_START);
    assign array_act_valid = (state == ARRAY_FEED);

    for (genvar r=0; r<ARRAY_SIZE; r++) begin : gen_array_interface
        logic [IDX_W-1:0] feed_index;
        assign array_weight_in[r] = weight_row_buffer[r];
        assign array_partial_in[r] = '0;
        assign feed_index = IDX_W'(feed_cycle) - IDX_W'(r);
        always_comb begin
            array_act_in[r] = '0;
            if (int'(feed_cycle) >= r && int'(feed_cycle) < r + ARRAY_SIZE)
                array_act_in[r] = a_row[r][feed_index*DATA_WIDTH +: DATA_WIDTH];
        end

        // Clear the A tile in parallel on the final B row. Only real
        // elements are then read from SRAM; all padding stays zero.
        // Every A tile is initialized before ARRAY_FEED.
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                // Contents intentionally retained; B_ROW initializes.
            end else if (state == B_ROW && row_idx == LAST) begin
                a_row[r] <= '0;
            end else if (state == A_CAPTURE && row_idx == IDX_W'(r)) begin
                for (int c=0;c<ARRAY_SIZE;c++) begin
                    if (col_idx == IDX_W'(c))
                        a_row[r][c*DATA_WIDTH +: DATA_WIDTH] <= valid_a ? sram_rd_data : '0;
                end
            end
        end

        for (genvar c=0;c<ARRAY_SIZE;c++) begin : gen_partial
            logic signed [ACC_WIDTH-1:0] partial_sum;
            assign accum_row[r][c*ACC_WIDTH +: ACC_WIDTH] = partial_sum;
            // TILE_INIT clears the entire output tile, before any K
            // tile contributes. Each collected column adds exactly
            // one signed array result, retaining modulo ACC_WIDTH.
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    // Contents intentionally retained; TILE_INIT clears.
                end else begin
                    if (state == TILE_INIT) partial_sum <= '0;
                    else if (state == ARRAY_COLLECT && array_result_valid &&
                             col_idx == IDX_W'(c))
                        partial_sum <= partial_sum + $signed(array_result[r]);
                end
            end
        end

        // Select column within each row, then one output row. Neither
        // selection crosses a flattened 2D buffer.
        assign accum_column[r*ACC_WIDTH +: ACC_WIDTH] =
            accum_row[r][col_idx*ACC_WIDTH +: ACC_WIDTH];
    end
    systolic_array #(.DATA_WIDTH(DATA_WIDTH), .ACC_WIDTH(ACC_WIDTH),
                     .ARRAY_SIZE(ARRAY_SIZE)) array (
        .clk(clk), .rst_n(rst_n), .load_weights(array_load_weights),
        .start_compute(array_start), .clear_acc(1'b0),
        .weight_in(array_weight_in), .weight_row(array_weight_row),
        .activation_in(array_act_in), .activation_valid(array_act_valid),
        .partial_sum_in(array_partial_in), .result_out(array_result),
        .result_valid(array_result_valid), .busy(array_busy)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            m_dim <= '0; n_dim <= '0; k_dim <= '0;
            m_base <= '0; n_base <= '0; k_base <= '0;
            a_base <= '0; b_base <= '0; c_base <= '0;
            transpose <= 1'b0; add_previous <= 1'b0; quantize <= 1'b0;
            q_scale <= '0; q_shift <= '0;
            selecting <= 1'b0; last_selection <= 1'b0; token_offset <= '0;
            best_valid <= 1'b0; best_score <= '0; best_token <= '0;
            row_idx <= '0; col_idx <= '0; feed_cycle <= '0;
            byte_idx <= '0; previous <= '0;
        end else begin
            case (state)
                IDLE: if (start) begin
                    m_dim <= dim_m; n_dim <= dim_n; k_dim <= dim_k;
                    a_base <= src_a_addr; b_base <= src_b_addr; c_base <= dst_addr;
                    transpose <= transpose_b; add_previous <= accumulate;
                    quantize <= requant_en; q_scale <= scale; q_shift <= shift;
                    selecting <= select_token && dim_m == 1 && !requant_en && !accumulate;
                    last_selection <= select_last;
                    token_offset <= token_base;
                    if (select_token && select_first) best_valid <= 1'b0;
                    m_base <= '0; n_base <= '0; k_base <= '0;
                    state <= (dim_m == 0 || dim_n == 0) ? DONE_STATE : TILE_INIT;
                end
                TILE_INIT: begin
                    row_idx <= '0; col_idx <= '0; byte_idx <= '0;
                    previous <= '0; k_base <= '0;
                    for (int c=0; c<ARRAY_SIZE; c++) weight_row_buffer[c] <= '0;
                    // K=0 produces zero (or existing C when accumulating).
                    if (k_dim == 0) state <= add_previous ? PREV_REQ : STORE_RESULT;
                    else state <= B_REQ;
                end
                B_REQ: state <= B_CAPTURE;
                B_CAPTURE: begin
                    weight_row_buffer[col_idx] <= valid_b ? sram_rd_data : '0;
                    if (last_c_col) state <= B_ROW;
                    else col_idx <= col_idx + 1'b1;
                end
                B_ROW: begin
                    // The array samples this row before the buffer clears.
                    // Padded columns and subsequent padded K rows are zero.
                    for (int c=0; c<ARRAY_SIZE; c++) weight_row_buffer[c] <= '0;
                    col_idx <= '0;
                    if (row_idx == LAST) begin
                        row_idx <= '0;
                        state <= A_REQ;
                    end else begin
                        row_idx <= row_idx + 1'b1;
                        // No SRAM request/capture for out-of-range K rows.
                        state <= global_k_row+17'd1 < {1'b0,k_dim} ? B_REQ : B_ROW;
                    end
                end
                A_REQ: state <= A_CAPTURE;
                A_CAPTURE: begin
                    if (last_a_col) begin
                        col_idx <= '0;
                        if (last_a_row) begin
                            row_idx <= '0;
                            state <= ARRAY_START;
                        end else begin
                            row_idx <= row_idx + 1'b1;
                            state <= A_REQ;
                        end
                    end else col_idx <= col_idx + 1'b1;
                end
                ARRAY_START: if (!array_busy) begin
                    feed_cycle <= '0;
                    state <= ARRAY_FEED;
                end
                ARRAY_FEED: begin
                    if (feed_cycle == TIME_W'(2*ARRAY_SIZE-1)) begin
                        col_idx <= '0;
                        state <= ARRAY_COLLECT;
                    end else feed_cycle <= feed_cycle + 1'b1;
                end
                ARRAY_COLLECT: if (array_result_valid) begin
                    if (col_idx == LAST) begin
                        row_idx <= '0; col_idx <= '0;
                        if (more_k_tiles) begin
                            k_base <= k_base + 16'(ARRAY_SIZE);
                            state <= B_REQ;
                        end else begin
                            byte_idx <= '0; previous <= '0;
                            state <= add_previous ? PREV_REQ : STORE_RESULT;
                        end
                    end else col_idx <= col_idx + 1'b1;
                end
                PREV_REQ: state <= PREV_CAPTURE;
                PREV_CAPTURE: begin
                    if (quantize) begin
                        previous <= ACC_WIDTH'($signed(sram_rd_data));
                        byte_idx <= '0;
                        state <= STORE_RESULT;
                    end else begin
                        previous[8*byte_idx +: 8] <= 8'(sram_rd_data);
                        if (byte_idx == 2'd3) begin
                            byte_idx <= '0;
                            state <= STORE_RESULT;
                        end else begin
                            byte_idx <= byte_idx + 1'b1;
                            state <= PREV_REQ;
                        end
                    end
                end
                STORE_RESULT: begin
                    // Compare each complete signed INT32 once, before serialization.
                    // An explicit valid bit permits the most negative possible score.
                    if (selecting && (!best_valid || output_sum > best_score ||
                        (output_sum == best_score && candidate_token < best_token))) begin
                        best_valid <= 1'b1;
                        best_score <= output_sum;
                        best_token <= candidate_token;
                    end
                    if (!selecting && !quantize && byte_idx != 2'd3)
                        byte_idx <= byte_idx + 1'b1;
                    else begin
                        byte_idx <= '0; previous <= '0;
                        if (!last_c_col) begin
                            col_idx <= col_idx + 1'b1;
                            state <= add_previous ? PREV_REQ : STORE_RESULT;
                        end else if (!last_c_row) begin
                            col_idx <= '0; row_idx <= row_idx + 1'b1;
                            state <= add_previous ? PREV_REQ : STORE_RESULT;
                        end else if (more_n_tiles) begin
                            n_base <= n_base + 16'(ARRAY_SIZE);
                            state <= TILE_INIT;
                        end else if (more_m_tiles) begin
                            n_base <= '0; m_base <= m_base + 16'(ARRAY_SIZE);
                            state <= TILE_INIT;
                        end else state <= (selecting && last_selection) ? STORE_TOKEN : DONE_STATE;
                    end
                end
                STORE_TOKEN: begin
                    if (byte_idx == 2'd3) state <= DONE_STATE;
                    else byte_idx <= byte_idx + 1'b1;
                end
                DONE_STATE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
