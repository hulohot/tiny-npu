// Verify numerical results in SRAM from real top-level vector instructions.
// No host emulation of the DUT output; golden expected bytes are test-only.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_vector.h"
#include "Vnpu_vector___024root.h"
#include "common/npu_program_test.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    constexpr uint16_t a = 0x0100, b = 0x0200, sum = 0x0300;
    constexpr uint16_t copy = 0x0400, mul = 0x0500, zero = 0x0600;
    constexpr uint16_t large_src = 0x1000, large_dst = 0x3000;
    constexpr uint16_t large_count = 4096;
    constexpr uint8_t sentinel = 0xA5;
    const std::vector<int> av = {10, 120, -120, -128, 127, -5};
    const std::vector<int> bv = {1, 20, -20, -128, 127, 64};
    const std::vector<int> qmul = {0, 19, 19, 127, 126, -2};
    std::vector<std::pair<uint16_t, uint8_t>> initial, expected;
    auto add = [&](uint16_t addr, int v) {
        initial.emplace_back(addr, static_cast<uint8_t>(v));
        expected.emplace_back(addr, static_cast<uint8_t>(v));
    };
    for (size_t i = 0; i < av.size(); ++i) {
        add(a + i, av[i]); add(b + i, bv[i]);
        initial.emplace_back(sum + i, sentinel);
        initial.emplace_back(copy + i, sentinel);
        initial.emplace_back(mul + i, sentinel);
        int s = std::clamp(av[i] + bv[i], -128, 127);
        expected.emplace_back(sum + i, static_cast<uint8_t>(s));
        expected.emplace_back(copy + i, static_cast<uint8_t>(s));
        expected.emplace_back(mul + i, static_cast<uint8_t>(qmul[i]));
    }
    add(sum - 1, sentinel); add(sum + av.size(), sentinel);
    add(copy - 1, sentinel); add(copy + av.size(), sentinel);
    add(mul - 1, sentinel); add(mul + av.size(), sentinel);
    add(zero, sentinel);
    add(large_dst - 1, sentinel); add(large_dst + large_count, sentinel);
    for (unsigned i = 0; i < large_count; ++i) {
        uint8_t value = static_cast<uint8_t>(i * 37 + 11);
        add(large_src + i, value);
        initial.emplace_back(large_dst + i, sentinel);
        expected.emplace_back(large_dst + i, value);
    }

    const uint16_t n = av.size();
    // Intentionally omit BARRIER: dependent instructions must serialize.
    std::vector<Instruction> program = {
        {OP_VEC_ADD, 0, sum, a, b, 0, n},
        {OP_VEC_COPY, 0, copy, sum, 0, 0, n},
        {OP_VEC_MUL, 0, mul, a, b, 0, n},
        {OP_VEC_COPY, 0, zero, a, 0, 0, 0},
        {OP_VEC_COPY, 0, large_dst, large_src, 0, 0, large_count},
        {OP_END}
    };

    return run_npu_program_test<Vnpu_vector>(
        "vector", program, initial,
        [&](Vnpu_vector& top) {
            const auto& mem = top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
            unsigned errors = 0;
            for (const auto& [addr, value] : expected) {
                if (mem[addr] != value) {
                    if (++errors <= 8)
                        std::cerr << "FAIL: SRAM[" << std::hex << addr << "] expected "
                                  << unsigned(value) << " got " << unsigned(mem[addr]) << '\n';
                }
            }
            if (errors) {
                std::cerr << std::dec << errors << " SRAM byte mismatches\n";
                return false;
            }
            std::cout << "PASS: ADD/MUL/COPY, dependent dispatch, zero count, 4096 elements and sentinels\n";
            return true;
        }, 30000);
}
