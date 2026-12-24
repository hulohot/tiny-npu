// 16x16 Systolic Array for Matrix Multiplication
// Weight-stationary interface, deterministic functional core.
//
// Notes:
// - Weights are pre-loaded by rows or columns via load_weights, load_columns, weight_row, weight_in.
// - During COMPUTE, activation_in is expected to be skewed by row (as in testbench).
// - Results are emitted column-by-column on result_out[row] with result_valid high
//   for ARRAY_SIZE cycles.

`timescale 1ns/1ps

module systolic_array #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH = 32,
    parameter ARRAY_SIZE = 16
)(
    input  logic                          clk,
    input  logic                          rst_n,

    // Control
    input  logic                          load_weights,   // Load weight matrix
    input  logic                          load_columns,   // weight_row indexes a column when set
    input  logic                          start_compute,  // Start computation
    input  logic                          clear_acc,      // Clear accumulators

    // Weight loading interface (row by row)
    input  logic [DATA_WIDTH-1:0]         weight_in [0:ARRAY_SIZE-1],
    input  logic [$clog2(ARRAY_SIZE)-1:0] weight_row,

    // Activation input (row-wise skewed stream)
    input  logic [DATA_WIDTH-1:0]         activation_in [0:ARRAY_SIZE-1],
    input  logic                          activation_valid,

    // Partial sum input (from previous tile)
    input  logic [ACC_WIDTH-1:0]          partial_sum_in [0:ARRAY_SIZE-1],

    // Output (one output column at a time, all rows in parallel)
    output logic [ACC_WIDTH-1:0]          result_out [0:ARRAY_SIZE-1],
    output logic                          result_valid,

    // Status
    output logic                          busy
);

    typedef enum logic [1:0] {
        IDLE,
        COMPUTE,
        OUTPUT
    } state_t;

    state_t state;

    localparam int IDX_WIDTH = $clog2(ARRAY_SIZE);

    // Column banks of B[k][j]. Each column has a packed vector of
    // ARRAY_SIZE signed DATA_WIDTH entries. Static bank boundaries keep
    // each MAC's variable selection local to one column, rather than
    // flattening a dynamic two-dimensional index across all weights.
    logic [ARRAY_SIZE*DATA_WIDTH-1:0] weight_col [0:ARRAY_SIZE-1];

    // Compute timeline counter
    logic [$clog2(ARRAY_SIZE*2+4)-1:0] cycle_count;

    // Output column pointer while result_valid is active
    logic [$clog2(ARRAY_SIZE)-1:0] out_col;

    assign busy = (state != IDLE);

    // Result valid during dedicated OUTPUT phase.
    assign result_valid = (state == OUTPUT);

    generate
        for (genvar c = 0; c < ARRAY_SIZE; c++) begin : gen_weight_col
            // Explicit row decode with static write slices. The old
            // value is consumed on a simultaneous load/compute edge.
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) weight_col[c] <= '0;
                else if (load_weights) begin
                    for (int k = 0; k < ARRAY_SIZE; k++) begin
                        if (load_columns && weight_row == IDX_WIDTH'(c))
                            weight_col[c][k*DATA_WIDTH +: DATA_WIDTH] <= weight_in[k];
                        else if (!load_columns && weight_row == IDX_WIDTH'(k))
                            weight_col[c][k*DATA_WIDTH +: DATA_WIDTH] <= weight_in[c];
                    end
                end
            end
        end

        for (genvar r = 0; r < ARRAY_SIZE; r++) begin : gen_row
            logic [IDX_WIDTH-1:0] k_index;
            logic row_active;
            logic [ARRAY_SIZE*ACC_WIDTH-1:0] result_row;

            // During the skewed timeline, A[r][k] arrives at r+k.
            // A bubble skips that cycle as before; it does not pause
            // the timeline. The narrowed index is used only when valid.
            assign row_active = (int'(cycle_count) >= r) &&
                                (int'(cycle_count) < r + ARRAY_SIZE);
            assign k_index = IDX_WIDTH'(cycle_count) - IDX_WIDTH'(r);

            for (genvar c = 0; c < ARRAY_SIZE; c++) begin : gen_col
                logic signed [DATA_WIDTH-1:0] selected_weight;
                logic signed [ACC_WIDTH-1:0] accum;
                assign selected_weight = $signed(weight_col[c][k_index*DATA_WIDTH +: DATA_WIDTH]);
                assign result_row[c*ACC_WIDTH +: ACC_WIDTH] = accum;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) accum <= '0;
                    else if (state == IDLE) begin
                        // Start takes precedence over a simultaneous clear.
                        if (start_compute) accum <= $signed(partial_sum_in[r]);
                        else if (clear_acc) accum <= '0;
                    end else if (state == COMPUTE && activation_valid && row_active) begin
                        accum <= accum + $signed(activation_in[r]) * selected_weight;
                    end
                end
            end

            // Column-ordered output, with a mux limited to this row.
            assign result_out[r] = result_row[out_col*ACC_WIDTH +: ACC_WIDTH];
        end
    endgenerate

    // The control timeline and interface are unchanged.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            cycle_count <= '0;
            out_col <= '0;
        end else begin
            case (state)
                IDLE: begin
                    cycle_count <= '0;
                    out_col <= '0;

                    if (start_compute) state <= COMPUTE;
                end

                COMPUTE: begin
                    cycle_count <= cycle_count + 1'b1;
                    if (cycle_count >= (ARRAY_SIZE*2 - 1)) begin
                        state <= OUTPUT;
                        cycle_count <= '0;
                        out_col <= '0;
                    end
                end

                OUTPUT: begin
                    if (out_col == $clog2(ARRAY_SIZE)'(ARRAY_SIZE-1)) begin
                        state <= IDLE;
                        out_col <= '0;
                    end else begin
                        out_col <= out_col + 1'b1;
                    end
                end

                default: begin
                    state <= IDLE;
                end
            endcase
        end
    end

endmodule
