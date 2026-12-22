// Controller regression: check actual 128-bit fetch addresses and completion.
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <verilated.h>
#include "Vmicrocode_controller.h"
#include "common/npu_utils.h"

static void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void run_program(const std::vector<uint8_t>& opcodes, unsigned length,
                        unsigned expected_fetches) {
    constexpr uint16_t base = 0xF600;
    Vmicrocode_controller top;
    top.clk = 0;
    top.rst_n = 0;
    top.start = 0;
    top.fault = 0;
    top.gemm_busy = top.softmax_busy = top.layernorm_busy = 0;
    top.gelu_busy = top.vec_busy = top.dma_busy = 0;
    top.all_engines_idle = 1;
    top.ucode_base_addr = base;
    top.ucode_length = length;
    for (int i = 0; i < 4; ++i) {
        top.clk = 0; top.eval();
        top.clk = 1; top.eval();
    }
    top.rst_n = 1;
    top.start = 1;
    top.clk = 0; top.eval();
    top.clk = 1; top.eval();
    top.start = 0;

    unsigned fetches = 0;
    bool done = false;
    for (unsigned cycle = 0; cycle < 100; ++cycle) {
        top.clk = 0; top.eval();
        // Model the existing asynchronous wide-read SRAM interface.
        if (top.sram_rd_en) {
            check(fetches < expected_fetches, "unexpected extra instruction fetch");
            check(top.sram_rd_addr == base + 16 * fetches,
                  "instruction fetch did not advance by 16 bytes");
            check(fetches < opcodes.size(), "fetch beyond program memory");
            top.sram_rd_data[0] = opcodes[fetches++];
            for (int word = 1; word < 4; ++word) top.sram_rd_data[word] = 0;
            top.eval();
        }
        top.clk = 1; top.eval();
        if (top.done) { done = true; break; }
    }
    check(done, "controller timed out");
    check(fetches == expected_fetches, "controller finished before expected fetches");
    top.final();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        run_program({OP_NOP, OP_NOP, OP_END, OP_NOP}, 4, 3);
        run_program({OP_NOP, OP_NOP}, 2, 2);
        run_program({}, 0, 0);
        std::cout << "PASS: aligned fetches, END and length-bound completion\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << '\n';
        return 1;
    }
}
