// Testbench for 16x16 Systolic Array
// Tests matrix multiplication with various sizes

#include <iostream>
#include <stdexcept>
#include <cstdint>
#include <cstring>
#include <verilated.h>
#include "Vsystolic_array.h"
#include "common/array_index_test.h"

static void tick(Vsystolic_array* array) {
    array->clk = 0; array->eval();
    array->clk = 1; array->eval();
}

// Golden reference: standard matrix multiplication
void golden_matmul(
    int8_t A[16][16],  // Input activation [M, K]
    int8_t B[16][16],  // Weight [K, N]
    int32_t C[16][16], // Output [M, N]
    int M, int K, int N
) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t sum = 0;
            for (int k = 0; k < K; k++) {
                sum += (int32_t)A[i][k] * (int32_t)B[k][j];
            }
            C[i][j] = sum;
        }
    }
}

void test_systolic_16x16x16() {
    std::cout << "Test: Systolic array 16x16x16 full matrix..." << std::endl;
    
    Vsystolic_array* array = new Vsystolic_array;
    
    // Initialize
    array->clk = 0;
    array->rst_n = 0;
    array->load_weights = 0;
    array->load_columns = 0;
    array->start_compute = 0;
    array->clear_acc = 0;
    array->activation_valid = 0;
    array->weight_row = 0;
    
    for (int i = 0; i < 16; i++) {
        array->activation_in[i] = 0;
        array->weight_in[i] = 0;
        array->partial_sum_in[i] = 0;
    }
    
    // Reset
    for (int i = 0; i < 10; i++) {
        tick(array);
    }
    array->rst_n = 1;
    array->clk = !array->clk;
    array->eval();
    
    // Test matrices
    int8_t A[16][16];  // Activations
    int8_t B[16][16];  // Weights
    int32_t expected[16][16];
    
    // Initialize test data
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            A[i][j] = (i + j) % 5 - 2;  // Small values: -2, -1, 0, 1, 2
            B[i][j] = (i * 3 + j * 2) % 7 - 3;  // -3 to 3
        }
    }
    
    // Compute golden reference
    golden_matmul(A, B, expected, 16, 16, 16);
    
    // Load weights into array (row by row)
    std::cout << "  Loading weights..." << std::endl;
    array->load_weights = 1;
    
    for (int row = 0; row < 16; row++) {
        array->weight_row = row;
        for (int col = 0; col < 16; col++) {
            array->weight_in[col] = B[row][col];
        }
        tick(array);
        tick(array);
    }
    
    array->load_weights = 0;
    array->load_columns = 0;
    tick(array);
    
    // Clear accumulators
    array->clear_acc = 1;
    tick(array);
    tick(array);
    array->clear_acc = 0;
    
    // Start computation
    std::cout << "  Starting computation..." << std::endl;
    array->start_compute = 1;
    tick(array);
    array->start_compute = 0;
    
    // Feed in activations (skewed to match systolic timing)
    // In a real systolic array, activations are fed diagonally
    // For simplicity, we'll feed row by row with proper timing
    
    array->activation_valid = 1;
    
    // Collect results
    int32_t results[16][16];
    bool got_result[16][16] = {false};
    int result_count = 0;
    int output_row = 0;
    
    // Run cycles (16 + 16 - 1 = 31 cycles for full matmul, plus padding for output)
    for (int cycle = 0; cycle < 60 && result_count < 256; cycle++) {
        // Input activations with skew
        // Row i starts at cycle i
        for (int row = 0; row < 16; row++) {
            int input_cycle = row;
            if (cycle >= input_cycle && cycle < input_cycle + 16) {
                int col = cycle - input_cycle;
                array->activation_in[row] = A[row][col];
            } else {
                array->activation_in[row] = 0;
            }
        }
        
        // Capture outputs when result_valid is asserted
        // result_valid is high during cycles 16-17 of COMPUTE state, then during OUTPUT state
        // Each result_valid cycle gives us one column of results across all rows
        if (array->result_valid && output_row < 16) {
            for (int row = 0; row < 16; row++) {
                results[row][output_row] = array->result_out[row];
                got_result[row][output_row] = true;
            }
            result_count += 16;
            output_row++;
        }
        
        tick(array);
    }
    
    // Check results
    std::cout << "  Checking results..." << std::endl;
    int errors = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            if (!got_result[i][j]) {
                std::cout << "  Missing result at [" << i << "][" << j << "]" << std::endl;
                errors++;
            } else if (results[i][j] != expected[i][j]) {
                if (errors < 5) {
                    std::cout << "  Mismatch at [" << i << "][" << j << "]: "
                              << "expected=" << expected[i][j] 
                              << " got=" << results[i][j] << std::endl;
                }
                errors++;
            }
        }
    }
    
    if (errors == 0) {
        std::cout << "  PASSED (256/256 values correct)" << std::endl;
    } else {
        std::cout << "  FAILED (" << errors << " errors)" << std::endl;
    }
    
    array->final();
    delete array;
    
    if (errors != 0) throw std::runtime_error("systolic numerical mismatch");
}

void test_systolic_small() {
    std::cout << "Test: Systolic array 4x4x4 small matrix..." << std::endl;
    
    Vsystolic_array* array = new Vsystolic_array;
    
    // Initialize
    array->clk = 0;
    array->rst_n = 0;
    for (int i = 0; i < 10; i++) {
        tick(array);
    }
    array->rst_n = 1;
    array->clk = !array->clk;
    array->eval();
    
    // Test with small identity-like matrices
    int8_t A[16][16] = {};
    int8_t B[16][16] = {};
    
    // A = identity (first 4x4)
    for (int i = 0; i < 4; i++) A[i][i] = 1;
    
    // B = simple values
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            B[i][j] = (i + 1) * (j + 1);
        }
    }
    
    // Load weights
    array->load_columns = 0;
    array->load_weights = 1;
    for (int row = 0; row < 16; row++) {
        array->weight_row = row;
        for (int col = 0; col < 16; col++) {
            array->weight_in[col] = B[row][col];
        }
        tick(array);
        tick(array);
    }
    array->load_weights = 0;
    array->load_columns = 0;
    tick(array);
    
    // Clear and start
    array->clear_acc = 1;
    tick(array);
    array->clear_acc = 0;
    
    array->start_compute = 1;
    tick(array);
    array->start_compute = 0;
    
    // Check every output column including the zero-padded rows and columns.
    array->activation_valid = 1;
    int out_col = 0;
    for (int cycle = 0; cycle < 60; cycle++) {
        for (int row = 0; row < 16; row++) {
            int col = cycle - row;
            array->activation_in[row] = (col >= 0 && col < 16) ? A[row][col] : 0;
        }
        if (array->result_valid) {
            if (out_col >= 16) throw std::runtime_error("extra output column");
            for (int row = 0; row < 16; row++) {
                int32_t expected = row < 4 ? B[row][out_col] : 0;
                if (int32_t(array->result_out[row]) != expected)
                    throw std::runtime_error("small systolic numerical mismatch");
            }
            ++out_col;
        }
        tick(array);
    }
    if (out_col != 16) throw std::runtime_error("missing output columns");

    std::cout << "  PASSED (systolic array functional)" << std::endl;
    
    array->final();
    delete array;
}

int main(int argc, char** argv) {
    std::cout << "========================================" << std::endl;
    std::cout << "    Systolic Array Testbench" << std::endl;
    std::cout << "========================================" << std::endl;
    
    Verilated::commandArgs(argc, argv);
    
    try {
        test_systolic_small();
        test_systolic_16x16x16();
        run_array_index_checks<Vsystolic_array,16>();
        
        std::cout << "\n========================================" << std::endl;
        std::cout << "    ALL TESTS PASSED!" << std::endl;
        std::cout << "========================================" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTEST FAILED: " << e.what() << std::endl;
        return 1;
    }
}
