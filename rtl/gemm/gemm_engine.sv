// GEMM Engine with Tiling Support
// Wraps systolic array with control logic for arbitrary matrix sizes

`timescale 1ns/1ps

module gemm_engine #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter ARRAY_SIZE = 16,
    parameter SRAM_ADDR_WIDTH = 16,
    parameter WORD_BYTES = 8,
    parameter CHUNKED_GEMV_MAX_K = 4864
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
    input  logic [31:0]               token_base,
    input  logic                      select_score,

    // SRAM interface (read)
    output logic [SRAM_ADDR_WIDTH-1:0] sram_rd_addr,
    input  logic [DATA_WIDTH-1:0]      sram_rd_data,
    input  logic [WORD_BYTES*8-1:0]   sram_rd_word,
    input  logic                       ucode_port_request, // yield streaming B read when code fetch is waiting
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

    // Functional tiled GEMM: word-wide SRAM reads fill zero-padded tiles,
    // the weight-stationary array consumes the skewed activation stream,
    // and 32-bit tile partials are accumulated before writing C.
    localparam int LANE_BITS = $clog2(WORD_BYTES);
    localparam int DELTA_WIDTH = 16+LANE_BITS;
    localparam int IDX_W = $clog2(ARRAY_SIZE);
    localparam int TIME_W = $clog2(2*ARRAY_SIZE+1);
    localparam logic [IDX_W-1:0] LAST = IDX_W'(ARRAY_SIZE-1);

    typedef enum logic [4:0] {
        IDLE, TILE_INIT, B_REQ, B_CAPTURE, B_ROW,
        A_REQ, A_CAPTURE, ARRAY_START, ARRAY_FEED, ARRAY_COLLECT,
        PREV_REQ, PREV_CAPTURE, STORE_RESULT, DONE_STATE, STORE_TOKEN,
        FAST_A_REQ, FAST_A_CAP, FAST_B_REQ, FAST_B_CAP, FAST_DRAIN, FAST_WRITE_DRAIN,
        RESULT_ADDR, RESULT_CAPTURE, RESULT_SCALE, RESULT_FORMAT, STORE_SCORE, FAST_RAW_ROW, FAST_RAW_WRITE
    } state_t;
    state_t state;

    logic [15:0] m_dim, n_dim, k_dim, m_base, n_base, k_base;
    logic [SRAM_ADDR_WIDTH-1:0] a_base, b_base, c_base;
    logic transpose, add_previous, quantize;
    logic selecting, last_selection, export_score;
    logic best_valid;
    logic signed [ACC_WIDTH-1:0] best_score;
    logic [31:0] best_token;
    logic [31:0] token_offset;
    logic [31:0] candidate_token;
    assign candidate_token = token_offset + 32'(global_n);
    logic [7:0] q_scale, q_shift;
    logic [IDX_W-1:0] row_idx, col_idx;
    logic [TIME_W-1:0] feed_cycle;
    logic [1:0] byte_idx;
    logic signed [ACC_WIDTH-1:0] previous, output_sum, result_sum;
    logic [SRAM_ADDR_WIDTH-1:0] result_addr;
    logic [31:0] result_bits;
    logic signed [63:0] result_scaled;

    logic [DATA_WIDTH-1:0] weight_row_buffer [0:ARRAY_SIZE-1];
    // Static activation and accumulation row banks. Local column
    // selects avoid flattening dynamic indices across the entire tile.
    logic [ARRAY_SIZE*DATA_WIDTH-1:0] a_row [0:ARRAY_SIZE-1];
    logic [ARRAY_SIZE*ACC_WIDTH-1:0] accum_row [0:ARRAY_SIZE-1];
    logic [ARRAY_SIZE*ACC_WIDTH-1:0] accum_column;
    logic signed [ACC_WIDTH-1:0] selected_accum;

    logic [16:0] global_m, global_n, global_k_col;
    logic [16:0] b_outer,b_inner,b_outer_dim,b_inner_dim;
    logic valid_b, valid_a, last_b_chunk, last_a_chunk, last_a_row, last_c_col, last_c_row;
    logic [IDX_W:0] a_count,b_count;
    logic [SRAM_ADDR_WIDTH-1:0] a_addr,b_addr;
    logic more_m_tiles, more_n_tiles, more_k_tiles;
    logic [SRAM_ADDR_WIDTH-1:0] a_offset, b_offset, c_offset;
    logic [31:0] store_bits;
    // Token selection is a matrix-vector product, not a 16x16 matrix
    // multiply. An aligned, transposed [N,K] weight tile with K<=64
    // can stream one SRAM word per cycle through a parameterized dot tree.
    // Also support non-accumulating requantized one-row projections with
    // physically transposed weights. Other commands retain the tiled
    // path, including unaligned rows and arbitrary K. Wide raw INT32 uses
    // the same bounded bank and a serial post-reduction drain.
    logic [WORD_BYTES*8-1:0] fast_activation [0:7];
    logic [2:0] fast_word_idx;
    logic [3:0] fast_words;
    // Large K uses at most eight cached activation words, reused across
    // an output tile of up to 32 rows. Keep only per-row 32-bit partial
    // accumulators across K chunks; no K-sized register array or read mux.
    localparam int CHUNK_ROWS=32;
    logic fast_chunked,fast_raw;
    logic signed [ACC_WIDTH-1:0] fast_raw_result;
    logic fast_raw_eligible;
    logic [31:0] fast_output_bytes;
    logic [15:0] fast_k_base, fast_chunk_bytes, fast_launch_words;
    logic [16:0] fast_next_chunk, fast_remaining_words;
    logic fast_chunk_eligible, fast_last_chunk;
    logic [SRAM_ADDR_WIDTH-1:0] fast_next_ptr;
    logic signed [ACC_WIDTH-1:0] chunk_partial [0:CHUNK_ROWS-1];
    logic [4:0] chunk_result_row;
    logic signed [ACC_WIDTH-1:0] chunk_combined, fast_full_result;
    logic fast_full_valid;
    logic [31:0] fast_full_token;
    logic fast_final_valid;
    logic signed [ACC_WIDTH-1:0] fast_final_result;
    logic [31:0] fast_final_token;
    logic [15:0] fast_n;
    logic [SRAM_ADDR_WIDTH-1:0] fast_ptr;
    logic fast_last_word, fast_last_row, fast_eligible, fast_wide, fast_wide_eligible;
    logic [SRAM_ADDR_WIDTH-1:0] fast_stride, fast_a_ptr;
    assign fast_wide_eligible = (dim_k[LANE_BITS-1:0]==0 && src_a_addr[LANE_BITS-1:0]==0 && src_b_addr[LANE_BITS-1:0]==0);
    assign fast_stride = fast_wide ? SRAM_ADDR_WIDTH'(WORD_BYTES) : SRAM_ADDR_WIDTH'(8);
    assign fast_a_ptr = a_base + SRAM_ADDR_WIDTH'(fast_k_base) + (fast_wide ? (SRAM_ADDR_WIDTH'(fast_word_idx)<<LANE_BITS) : (SRAM_ADDR_WIDTH'(fast_word_idx)<<3));
    // Small or unaligned-to-wide GEMV still consumes eight aligned bytes.
    function automatic logic [WORD_BYTES*8-1:0] select_fast_word(
        input logic [WORD_BYTES*8-1:0] word, input logic [SRAM_ADDR_WIDTH-1:0] addr);
        select_fast_word = fast_wide ? word : (WORD_BYTES*8)'(word[8*int'(addr[LANE_BITS-1:0])+:64]);
    endfunction
    // Capture the SRAM word before doing any arithmetic. Keep a valid,
    // row-end and token tag alongside every pipeline stage.
    logic [WORD_BYTES*8-1:0] fast_weight_cap, fast_act_cap;
    logic fast_cap_valid, fast_cap_end;
    logic [31:0] fast_cap_token;
    logic signed [15:0] fast_products [0:WORD_BYTES-1];
    logic signed [15:0] fast_product_pipe [0:WORD_BYTES-1];
    logic fast_product_valid, fast_product_end;
    logic [31:0] fast_product_token;
    logic signed [16:0] fast_pair [0:WORD_BYTES/2-1];
    logic signed [16:0] fast_pair_pipe [0:WORD_BYTES/2-1];
    logic fast_pair_valid, fast_pair_end;
    logic [31:0] fast_pair_token;
    logic signed [DELTA_WIDTH-1:0] fast_tree [1:WORD_BYTES-1] /* verilator split_var */;
    logic signed [DELTA_WIDTH-1:0] fast_delta, fast_delta_pipe;
    logic signed [ACC_WIDTH-1:0] fast_partial, fast_total;
    logic fast_valid, fast_end_pipe;
    logic [31:0] fast_token_pipe;
    logic fast_result_valid;
    logic signed [ACC_WIDTH-1:0] fast_result;
    logic [31:0] fast_result_token;
    logic fast_store_valid;
    logic [SRAM_ADDR_WIDTH-1:0] fast_store_addr;
    logic [DATA_WIDTH-1:0] fast_store_data;

    // A streamed quantized projection reads weights while writing results.
    // At wider physical word granularity, even nonoverlapping bytes can
    // collide in the same SRAM macro word. Retain the serial tiled path
    // for such commands. Raw token selection writes only after drain.
    logic fast_output_disjoint;
    assign fast_output_bytes=requant_en ? 32'(dim_n) : (32'(dim_n)<<2);
    assign fast_output_disjoint = WORD_BYTES==8 || select_token ||
        ((32'(dst_addr)+fast_output_bytes+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(src_b_addr)>>LANE_BITS) ||
        ((32'(src_b_addr)+32'(dim_n)*32'(dim_k)+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(dst_addr)>>LANE_BITS);
    logic chunk_dst_disjoint, chunk_ranges_valid;
    // The activation must survive until the last K chunk. For quantized
    // output require word-disjoint A/C and B/C, even on the 64-bit path.
    assign chunk_dst_disjoint = select_token ||
        ((((32'(dst_addr)+fast_output_bytes+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(src_a_addr)>>LANE_BITS) ||
          ((32'(src_a_addr)+32'(dim_k)+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(dst_addr)>>LANE_BITS)) &&
         (((32'(dst_addr)+fast_output_bytes+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(src_b_addr)>>LANE_BITS) ||
          ((32'(src_b_addr)+32'(dim_n)*32'(dim_k)+32'(WORD_BYTES-1))>>LANE_BITS) <= (32'(dst_addr)>>LANE_BITS)));
    assign chunk_ranges_valid = 32'(src_a_addr)+32'(dim_k)<=32'd65536 &&
        32'(src_b_addr)+32'(dim_n)*32'(dim_k)<=32'd65536 &&
        32'(dst_addr)+(select_token ? (select_score ? 32'd8 : 32'd4) : fast_output_bytes)<=32'd65536;
    assign fast_chunk_eligible = dim_k>64 && int'(dim_k)<=CHUNKED_GEMV_MAX_K &&
        dim_n<=16'(CHUNK_ROWS) && chunk_dst_disjoint && chunk_ranges_valid;
    assign fast_raw_eligible=!requant_en && !select_token && fast_chunk_eligible;
    assign fast_launch_words=fast_wide_eligible ? (dim_k>>LANE_BITS) : (dim_k>>3);
    assign fast_chunk_bytes=fast_wide ? (16'(fast_words)<<LANE_BITS) : (16'(fast_words)<<3);
    assign fast_next_chunk={1'b0,fast_k_base}+{1'b0,fast_chunk_bytes};
    assign fast_last_chunk=!fast_chunked || fast_next_chunk>={1'b0,k_dim};
    assign fast_remaining_words=fast_wide ? (({1'b0,k_dim}-fast_next_chunk)>>LANE_BITS) :
                                                   (({1'b0,k_dim}-fast_next_chunk)>>3);
    // At a chunk row end, jump across the unconsumed K span to the
    // next output row's same chunk; legacy path remains consecutive.
    assign fast_next_ptr=fast_chunked && fast_last_word ?
        fast_ptr + SRAM_ADDR_WIDTH'(k_dim-fast_chunk_bytes) + fast_stride : fast_ptr + fast_stride;
    assign chunk_result_row=selecting ? fast_result_token[4:0]-token_offset[4:0] : fast_result_token[4:0];
    assign chunk_combined=fast_result+(fast_k_base==0 ? ACC_WIDTH'(0) : chunk_partial[chunk_result_row]);
    assign fast_final_valid=fast_chunked ? fast_full_valid : fast_result_valid;
    assign fast_final_result=fast_chunked ? fast_full_result : fast_result;
    assign fast_final_token=fast_chunked ? fast_full_token : fast_result_token;
    assign fast_eligible = DATA_WIDTH==8 && ACC_WIDTH==32 && fast_output_disjoint &&
        dim_m==1 && transpose_b && !accumulate &&
        ((select_token && !requant_en) || (!select_token && (requant_en || fast_raw_eligible))) &&
        dim_n!=0 && dim_k>=8 && (dim_k<=64 || fast_chunk_eligible) && dim_k[2:0]==0 &&
        src_a_addr[2:0]==0 && src_b_addr[2:0]==0;
    assign fast_last_word = {1'b0,fast_word_idx}+4'd1==fast_words;
    assign fast_last_row = {1'b0,fast_n}+17'd1>={1'b0,n_dim};

    // Signed 8x8 products and a balanced tree, partitioned between
    // captured operands, products, pair sums and final delta. The
    // pipeline accepts one SRAM word per cycle, including row boundaries.
    for (genvar i=0; i<WORD_BYTES; i++) begin : gen_fast_products
        assign fast_products[i] =
            $signed(fast_act_cap[8*i+:8]) *
            $signed(fast_weight_cap[8*i+:8]);
    end
    for (genvar i=0; i<WORD_BYTES/2; i++) begin : gen_fast_pair
        assign fast_pair[i] = 17'(fast_product_pipe[2*i])+17'(fast_product_pipe[2*i+1]);
    end
    for (genvar i=0; i<WORD_BYTES/2; i++) begin : gen_fast_leaf
        assign fast_tree[WORD_BYTES/2+i] = DELTA_WIDTH'(fast_pair_pipe[i]);
    end
    for (genvar i=1; i<WORD_BYTES/2; i++) begin : gen_fast_tree
        assign fast_tree[i]=fast_tree[2*i]+fast_tree[2*i+1];
    end
    assign fast_delta = fast_tree[1];
    assign fast_total = fast_partial + ACC_WIDTH'(fast_delta_pipe);

    assign global_m = {1'b0,m_base} + 17'(row_idx);
    assign global_n = {1'b0,n_base} + 17'(col_idx);
    // Transposed B is physically [N,K]. Read its contiguous K rows and
    // load them as columns of the logical array weight tile. This removes
    // strided byte accesses without any software-side transpose.
    assign b_outer = (transpose ? {1'b0,n_base} : {1'b0,k_base}) + 17'(row_idx);
    assign b_inner = (transpose ? {1'b0,k_base} : {1'b0,n_base}) + 17'(col_idx);
    assign b_outer_dim = transpose ? {1'b0,n_dim} : {1'b0,k_dim};
    assign b_inner_dim = transpose ? {1'b0,k_dim} : {1'b0,n_dim};
    assign global_k_col = {1'b0,k_base} + 17'(col_idx);
    assign valid_b = b_outer < b_outer_dim && b_inner < b_inner_dim;
    assign valid_a = global_m < {1'b0,m_dim} && global_k_col < {1'b0,k_dim};
    assign more_m_tiles = {1'b0,m_base}+17'(ARRAY_SIZE) < {1'b0,m_dim};
    assign more_n_tiles = {1'b0,n_base}+17'(ARRAY_SIZE) < {1'b0,n_dim};
    assign more_k_tiles = {1'b0,k_base}+17'(ARRAY_SIZE) < {1'b0,k_dim};
    // Only lanes in the current tile and logical row are consumed.
    // A synchronous aligned word can contain other bytes; they are ignored.
    function automatic logic [IDX_W:0] chunk_count(
        input logic [LANE_BITS-1:0] lane,
        input logic [16:0] index, limit,
        input logic [IDX_W-1:0] tile_col
    );
        logic [16:0] count;
        begin
            count = 17'(WORD_BYTES) - 17'(lane);
            if (index >= limit) count = '0;
            else if (count > limit-index) count=limit-index;
            if (count > 17'(ARRAY_SIZE)-17'(tile_col))
                count=17'(ARRAY_SIZE)-17'(tile_col);
            chunk_count=(IDX_W+1)'(count);
        end
    endfunction
    assign a_addr = a_base+a_offset;
    assign b_addr = b_base+b_offset;
    assign a_count = chunk_count(a_addr[LANE_BITS-1:0],global_k_col,{1'b0,k_dim},col_idx);
    assign b_count = chunk_count(b_addr[LANE_BITS-1:0],b_inner,b_inner_dim,col_idx);
    assign last_a_chunk = 17'(col_idx)+17'(a_count)>=17'(ARRAY_SIZE) ||
                          global_k_col+17'(a_count)>={1'b0,k_dim};
    assign last_b_chunk = 17'(col_idx)+17'(b_count)>=17'(ARRAY_SIZE) ||
                          b_inner+17'(b_count)>=b_inner_dim;
    assign last_a_row = row_idx == LAST || global_m+17'd1 >= {1'b0,m_dim};
    assign last_c_col = col_idx == LAST || global_n+17'd1 >= {1'b0,n_dim};
    assign last_c_row = row_idx == LAST || global_m+17'd1 >= {1'b0,m_dim};

    assign a_offset = SRAM_ADDR_WIDTH'(32'(global_m)*32'(k_dim) + 32'(global_k_col));
    assign b_offset = SRAM_ADDR_WIDTH'(32'(b_outer)*32'(b_inner_dim) + 32'(b_inner));
    assign c_offset = SRAM_ADDR_WIDTH'((32'(global_m)*32'(n_dim) + 32'(global_n)) *
                      (quantize ? 32'd1 : 32'd4));

    // Round-half-up, matching the Python golden reference for the INT8 path.
    // Widen before multiply; for shifts >= 63 every possible INT32*uint8
    // value rounds to zero. Raw output is signed INT32 little endian.
    function automatic logic [7:0] requantize_scaled(
        input logic signed [63:0] product,
        input logic [7:0] shift_amount
    );
        logic signed [63:0] scaled;
        begin
            scaled = product;
            if (shift_amount >= 8'd63) scaled = '0;
            else if (shift_amount != 0)
                scaled = (scaled + (64'sd1 <<< (shift_amount-8'd1))) >>> shift_amount;
            if (scaled > 64'sd127) requantize_scaled = 8'h7f;
            else if (scaled < -64'sd128) requantize_scaled = 8'h80;
            else requantize_scaled = scaled[7:0];
        end
    endfunction
    function automatic logic [7:0] requantize(
        input logic signed [ACC_WIDTH-1:0] acc,
        input logic [7:0] multiplier, input logic [7:0] shift_amount
    );
        logic signed [63:0] product;
        begin
            product = 64'($signed(acc)) * $signed({1'b0,multiplier});
            requantize = requantize_scaled(product,shift_amount);
        end
    endfunction
    assign selected_accum = $signed(accum_column[row_idx*ACC_WIDTH +: ACC_WIDTH]);
    assign output_sum = selected_accum +
                        (add_previous ? previous : ACC_WIDTH'(0));
    assign store_bits = result_bits;

    always_comb begin
        sram_rd_en = 1'b0;
        sram_rd_addr = '0;
        case (state)
            B_REQ: begin
                sram_rd_en = valid_b;
                sram_rd_addr = b_addr;
            end
            B_CAPTURE: begin
                // Capture the previous word while issuing the next chunk.
                sram_rd_en = valid_b && !last_b_chunk;
                sram_rd_addr = b_addr + SRAM_ADDR_WIDTH'(b_count);
            end
            A_REQ: begin
                sram_rd_en = valid_a;
                sram_rd_addr = a_addr;
            end
            A_CAPTURE: begin
                // Request only the next chunk of the same logical row.
                sram_rd_en = valid_a && !last_a_chunk;
                sram_rd_addr = a_addr + SRAM_ADDR_WIDTH'(a_count);
            end
            FAST_A_REQ: begin
                sram_rd_en = 1'b1;
                sram_rd_addr = a_base + SRAM_ADDR_WIDTH'(fast_k_base);
            end
            FAST_A_CAP: begin
                sram_rd_en = !fast_last_word;
                sram_rd_addr = fast_a_ptr + fast_stride;
            end
            FAST_B_REQ: begin
                sram_rd_en = !ucode_port_request;
                sram_rd_addr = fast_ptr;
            end
            FAST_B_CAP: begin
                sram_rd_en = !ucode_port_request && !(fast_last_word && fast_last_row);
                sram_rd_addr = fast_next_ptr;
            end
            PREV_REQ: begin
                sram_rd_en = 1'b1;
                sram_rd_addr = result_addr + SRAM_ADDR_WIDTH'(byte_idx);
            end
            default: begin end
        endcase
    end
    assign sram_wr_en = fast_store_valid || (state == STORE_RESULT && !selecting) || state == STORE_TOKEN || state == STORE_SCORE || state == FAST_RAW_WRITE;
    assign sram_wr_addr = fast_store_valid ? fast_store_addr :
        (state == FAST_RAW_WRITE ? c_base+(SRAM_ADDR_WIDTH'(fast_n)<<2) : state == STORE_SCORE ? c_base+SRAM_ADDR_WIDTH'(4) : state == STORE_TOKEN ? c_base : result_addr) + SRAM_ADDR_WIDTH'(byte_idx);
    assign sram_wr_data = fast_store_valid ? fast_store_data :
        DATA_WIDTH'(state == FAST_RAW_WRITE ? fast_raw_result[8*byte_idx +: 8] : state == STORE_SCORE ? best_score[8*byte_idx +: 8] : state == STORE_TOKEN ? best_token[8*byte_idx +: 8] : store_bits[8*byte_idx +: 8]);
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
                    if (valid_a && c>=int'(col_idx) && c<int'(col_idx)+int'(a_count))
                        a_row[r][c*DATA_WIDTH +: DATA_WIDTH] <=
                            DATA_WIDTH'(sram_rd_word[8*LANE_BITS'(c-int'(col_idx)+int'(a_addr[LANE_BITS-1:0]))+:8]);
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
        .load_columns(transpose),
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
            selecting <= 1'b0; last_selection <= 1'b0; export_score <= 1'b0; token_offset <= '0;
            best_valid <= 1'b0; best_score <= '0; best_token <= '0;
            row_idx <= '0; col_idx <= '0; feed_cycle <= '0;
            byte_idx <= '0; previous <= '0;
            result_addr <= '0; result_sum <= '0; result_bits <= '0; result_scaled <= '0;
            fast_word_idx <= '0; fast_words <= '0; fast_n <= '0; fast_wide <= 1'b0;
            fast_ptr <= '0; fast_partial <= '0;
            fast_chunked<=1'b0; fast_raw<=1'b0; fast_raw_result<='0; fast_k_base<='0; fast_full_valid<=1'b0; fast_full_result<='0; fast_full_token<='0;
            fast_weight_cap <= '0; fast_act_cap <= '0;
            fast_cap_valid <= 1'b0; fast_cap_end <= 1'b0; fast_cap_token <= '0;
            fast_product_valid <= 1'b0; fast_product_end <= 1'b0; fast_product_token <= '0;
            for (int i=0; i<WORD_BYTES; i++) fast_product_pipe[i] <= '0;
            fast_pair_valid <= 1'b0; fast_pair_end <= 1'b0; fast_pair_token <= '0;
            for (int i=0; i<WORD_BYTES/2; i++) fast_pair_pipe[i] <= '0;
            fast_delta_pipe <= '0; fast_valid <= 1'b0; fast_end_pipe <= 1'b0; fast_token_pipe <= '0;
            fast_result_valid <= 1'b0; fast_result <= '0; fast_result_token <= '0;
            fast_store_valid <= 1'b0; fast_store_addr <= '0; fast_store_data <= '0;
        end else begin
            // Independent valid tags advance on bubbles as well as
            // consecutive accepted reads, so arbitrated fetch pauses
            // cannot stale or duplicate any dot contribution.
            fast_cap_valid <= 1'b0;
            fast_product_valid <= fast_cap_valid;
            if (fast_cap_valid) begin
                for (int i=0; i<WORD_BYTES; i++) fast_product_pipe[i] <= fast_products[i];
                fast_product_end <= fast_cap_end;
                fast_product_token <= fast_cap_token;
            end
            fast_pair_valid <= fast_product_valid;
            if (fast_product_valid) begin
                for (int i=0; i<WORD_BYTES/2; i++) fast_pair_pipe[i] <= fast_pair[i];
                fast_pair_end <= fast_product_end;
                fast_pair_token <= fast_product_token;
            end
            fast_valid <= fast_pair_valid;
            if (fast_pair_valid) begin
                fast_delta_pipe <= fast_delta;
                fast_end_pipe <= fast_pair_end;
                fast_token_pipe <= fast_pair_token;
            end
            // Consume the registered contribution using the same ACC_WIDTH
            // modulo arithmetic as the tiled array. Capture each finished
            // row separately from the requantization/argmax stage.
            fast_result_valid <= 1'b0;
            if (fast_valid) begin
                if (fast_end_pipe) begin
                    fast_partial <= '0;
                    fast_result <= fast_total;
                    fast_result_token <= fast_token_pipe;
                    fast_result_valid <= 1'b1;
                end else fast_partial <= fast_total;
            end
            // The row partial array is written by every nonfinal chunk;
            // first chunk overwrites stale entries. A registered final
            // chunk sum separates the dynamic row mux/add from requant
            // and comparison. Legacy K<=64 still uses its old stage.
            fast_full_valid<=1'b0;
            if(fast_chunked && fast_result_valid) begin
                if(fast_raw) begin
                    chunk_partial[chunk_result_row]<=chunk_combined;
                end else if(fast_last_chunk) begin
                    fast_full_result<=chunk_combined;
                    fast_full_token<=fast_result_token;
                    fast_full_valid<=1'b1;
                end else chunk_partial[chunk_result_row]<=chunk_combined;
            end
            fast_store_valid <= 1'b0;
            if (fast_final_valid) begin
                if (selecting) begin
                    if (!best_valid || fast_final_result > best_score ||
                        (fast_final_result == best_score && fast_final_token < best_token)) begin
                        best_valid <= 1'b1;
                        best_score <= fast_final_result;
                        best_token <= fast_final_token;
                    end
                end else begin
                    fast_store_valid <= 1'b1;
                    fast_store_addr <= c_base + SRAM_ADDR_WIDTH'(fast_final_token);
                    fast_store_data <= DATA_WIDTH'(requantize(fast_final_result,q_scale,q_shift));
                end
            end
            case (state)
                IDLE: if (start) begin
                    m_dim <= dim_m; n_dim <= dim_n; k_dim <= dim_k;
                    a_base <= src_a_addr; b_base <= src_b_addr; c_base <= dst_addr;
                    transpose <= transpose_b; add_previous <= accumulate;
                    quantize <= requant_en; q_scale <= scale; q_shift <= shift;
                    selecting <= select_token && dim_m == 1 && !requant_en && !accumulate;
                    last_selection <= select_last;
                    export_score <= select_score;
                    token_offset <= token_base;
                    if (select_token && select_first) best_valid <= 1'b0;
                    m_base <= '0; n_base <= '0; k_base <= '0;
                    if (fast_eligible) begin
                        fast_word_idx <= '0;
                        fast_wide <= fast_wide_eligible;
                        fast_chunked<=fast_chunk_eligible; fast_raw<=fast_raw_eligible; fast_k_base<='0;
                        fast_words <= fast_chunk_eligible && fast_launch_words>8 ? 4'd8 : 4'(fast_launch_words);
                        fast_n <= '0;
                        fast_ptr <= src_b_addr;
                        fast_partial <= '0;
                        byte_idx <= '0;
                        state <= FAST_A_REQ;
                    end else state <= (dim_m == 0 || dim_n == 0) ? DONE_STATE : TILE_INIT;
                end
                FAST_A_REQ: state <= FAST_A_CAP;
                FAST_A_CAP: begin
                    fast_activation[fast_word_idx] <= select_fast_word(sram_rd_word,fast_a_ptr);
                    if (fast_last_word) begin
                        fast_word_idx <= '0;
                        state <= FAST_B_REQ;
                    end else fast_word_idx <= fast_word_idx + 1'b1;
                end
                FAST_B_REQ: if (!ucode_port_request) state <= FAST_B_CAP;
                FAST_B_CAP: begin
                    fast_weight_cap <= select_fast_word(sram_rd_word,fast_ptr);
                    fast_act_cap <= fast_activation[fast_word_idx];
                    fast_cap_valid <= 1'b1;
                    fast_cap_end <= fast_last_word;
                    fast_cap_token <= selecting ? token_offset+32'(fast_n) : 32'(fast_n);
                    fast_ptr <= fast_next_ptr;
                    if (fast_last_word) begin
                        fast_word_idx <= '0;
                        if (fast_last_row) state <= FAST_DRAIN;
                        else fast_n <= fast_n+1'b1;
                    end else fast_word_idx <= fast_word_idx+1'b1;
                    // Consume the previous accepted weight word, but when
                    // microcode needs port B don't issue the next read.
                    // Retry that exact next word in FAST_B_REQ. This lets
                    // the controller dispatch overlapped DDR prefetches.
                    if (ucode_port_request && !(fast_last_word && fast_last_row))
                        state <= FAST_B_REQ;
                end
                FAST_DRAIN: begin
                    // All accepted reads have tags in the pipeline. Wait
                    // until the final row has reached the compare/store
                    // stage and the last quantized write has committed.
                    if (!(fast_cap_valid || fast_product_valid || fast_pair_valid ||
                          fast_valid || fast_result_valid || fast_full_valid || fast_store_valid)) begin
                        byte_idx <= '0;
                        if(!fast_last_chunk) begin
                            fast_k_base<=16'(fast_next_chunk);
                            fast_words<=fast_remaining_words>8 ? 4'd8 : 4'(fast_remaining_words);
                            fast_word_idx<='0; fast_n<='0;
                            fast_ptr<=b_base+SRAM_ADDR_WIDTH'(fast_next_chunk);
                            state<=FAST_A_REQ;
                        end else if(fast_raw) begin
                            fast_n<='0;state<=FAST_RAW_ROW;
                        end else state <= !selecting ? FAST_WRITE_DRAIN : (last_selection ? STORE_TOKEN : DONE_STATE);
                    end
                end
                // Keep the original explicit completion fence for writes.
                FAST_WRITE_DRAIN: state <= DONE_STATE;
                // The final chunk overwrites every bank entry with its
                // complete signed INT32 dot. Read one row into a register,
                // then write all four little-endian bytes after all reads.
                FAST_RAW_ROW: begin
                    fast_raw_result<=chunk_partial[fast_n[4:0]];
                    byte_idx<='0;state<=FAST_RAW_WRITE;
                end
                FAST_RAW_WRITE: begin
                    if(byte_idx==2'd3) begin
                        if(fast_last_row) state<=DONE_STATE;
                        else begin fast_n<=fast_n+1'b1;state<=FAST_RAW_ROW;end
                    end else byte_idx<=byte_idx+1'b1;
                end
                TILE_INIT: begin
                    row_idx <= '0; col_idx <= '0; byte_idx <= '0;
                    previous <= '0; k_base <= '0;
                    for (int c=0; c<ARRAY_SIZE; c++) weight_row_buffer[c] <= '0;
                    // K=0 produces zero (or existing C when accumulating).
                    if (k_dim == 0) state <= RESULT_ADDR;
                    else state <= B_REQ;
                end
                B_REQ: state <= B_CAPTURE;
                B_CAPTURE: begin
                    for (int c=0;c<ARRAY_SIZE;c++) begin
                        if (valid_b && c>=int'(col_idx) && c<int'(col_idx)+int'(b_count))
                            weight_row_buffer[c] <=
                                DATA_WIDTH'(sram_rd_word[8*LANE_BITS'(c-int'(col_idx)+int'(b_addr[LANE_BITS-1:0]))+:8]);
                    end
                    if (last_b_chunk) state <= B_ROW;
                    else col_idx <= col_idx + IDX_W'(b_count);
                end
                B_ROW: begin
                    // The array samples this row before the buffer clears.
                    // Padded inner lanes and subsequent padded outer rows are zero.
                    for (int c=0; c<ARRAY_SIZE; c++) weight_row_buffer[c] <= '0;
                    col_idx <= '0;
                    if (row_idx == LAST) begin
                        row_idx <= '0;
                        state <= A_REQ;
                    end else begin
                        row_idx <= row_idx + 1'b1;
                        // No SRAM request/capture for out-of-range K rows.
                        state <= b_outer+17'd1 < b_outer_dim ? B_REQ : B_ROW;
                    end
                end
                A_REQ: state <= A_CAPTURE;
                A_CAPTURE: begin
                    if (last_a_chunk) begin
                        col_idx <= '0;
                        if (last_a_row) begin
                            row_idx <= '0;
                            state <= ARRAY_START;
                        end else begin
                            row_idx <= row_idx + 1'b1;
                            state <= A_REQ;
                        end
                    end else col_idx <= col_idx + IDX_W'(a_count);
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
                            state <= RESULT_ADDR;
                        end
                    end else col_idx <= col_idx + 1'b1;
                end
                // Tiled output processing is not the one-word/cycle
                // streaming path. Register the address and selected sum
                // before formatting data for the SRAM input pins.
                RESULT_ADDR: begin
                    result_addr <= c_base + c_offset;
                    if (add_previous) state <= PREV_REQ;
                    else begin
                        // Address and sum are independent; take both
                        // registers on the same edge when there is no
                        // previous SRAM value to read.
                        result_sum <= output_sum;
                        state <= selecting ? STORE_RESULT :
                                 (quantize ? RESULT_SCALE : RESULT_FORMAT);
                    end
                end
                PREV_REQ: state <= PREV_CAPTURE;
                PREV_CAPTURE: begin
                    if (quantize) begin
                        previous <= ACC_WIDTH'($signed(sram_rd_data));
                        byte_idx <= '0;
                        state <= RESULT_CAPTURE;
                    end else begin
                        previous[8*byte_idx +: 8] <= 8'(sram_rd_data);
                        if (byte_idx == 2'd3) begin
                            byte_idx <= '0;
                            state <= RESULT_CAPTURE;
                        end else begin
                            byte_idx <= byte_idx + 1'b1;
                            state <= PREV_REQ;
                        end
                    end
                end
                RESULT_CAPTURE: begin
                    result_sum <= output_sum;
                    state <= quantize ? RESULT_SCALE : RESULT_FORMAT;
                end
                RESULT_SCALE: begin
                    result_scaled <= 64'($signed(result_sum)) * $signed({1'b0,q_scale});
                    state <= RESULT_FORMAT;
                end
                RESULT_FORMAT: begin
                    result_bits <= quantize ? {24'd0,requantize_scaled(result_scaled,q_shift)} :
                                             32'(result_sum);
                    state <= STORE_RESULT;
                end
                STORE_RESULT: begin
                    // Compare each complete signed INT32 once, before serialization.
                    // An explicit valid bit permits the most negative possible score.
                    if (selecting && (!best_valid || result_sum > best_score ||
                        (result_sum == best_score && candidate_token < best_token))) begin
                        best_valid <= 1'b1;
                        best_score <= result_sum;
                        best_token <= candidate_token;
                    end
                    if (!selecting && !quantize && byte_idx != 2'd3)
                        byte_idx <= byte_idx + 1'b1;
                    else begin
                        byte_idx <= '0; previous <= '0;
                        if (!last_c_col) begin
                            col_idx <= col_idx + 1'b1;
                            state <= RESULT_ADDR;
                        end else if (!last_c_row) begin
                            col_idx <= '0; row_idx <= row_idx + 1'b1;
                            state <= RESULT_ADDR;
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
                    if (byte_idx == 2'd3) begin
                        byte_idx <= '0;
                        state <= export_score ? STORE_SCORE : DONE_STATE;
                    end else byte_idx <= byte_idx + 1'b1;
                end
                STORE_SCORE: begin
                    if (byte_idx == 2'd3) state <= DONE_STATE;
                    else byte_idx <= byte_idx + 1'b1;
                end
                DONE_STATE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
