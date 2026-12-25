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

    // Preserve the former forward byte-copy semantics even when the
    // destination overlaps source and straddles a 4 KiB depth bank.
    constexpr uint16_t alias=0x6ffd, alias_count=11;
    for(unsigned i=0;i<=alias_count;i++) {
        initial.emplace_back(alias+i,uint8_t(0x32+i));
        expected.emplace_back(alias+i,0x32);
    }
    add(alias-1,sentinel); add(alias+alias_count+1,sentinel);
    // Both operands are read for each element before writing in place.
    constexpr uint16_t in_place=0x7ffd, rhs=0x9005;
    for(unsigned i=0;i<av.size();++i) {
        initial.emplace_back(in_place+i,uint8_t(av[i]));
        add(rhs+i,bv[i]);
        expected.emplace_back(in_place+i,uint8_t(std::clamp(av[i]+bv[i],-128,127)));
    }
    add(in_place-1,sentinel); add(in_place+av.size(),sentinel);
    const uint16_t n = av.size();
    // Intentionally omit BARRIER: dependent instructions must serialize.
    std::vector<Instruction> program = {
        {OP_VEC_ADD, 0, sum, a, b, 0, n},
        {OP_VEC_COPY, 0, copy, sum, 0, 0, n},
        {OP_VEC_MUL, 0, mul, a, b, 0, n},
        {OP_VEC_COPY, 0, zero, a, 0, 0, 0},
        {OP_VEC_COPY, 0, large_dst, large_src, 0, 0, large_count},
        {OP_VEC_COPY, 0, alias+1, alias, 0, 0, alias_count},
        {OP_VEC_ADD, 0, in_place, in_place, rhs, 0, n},
        {OP_END}
    };

    int legacy_status=run_npu_program_test<Vnpu_vector>(
        "vector", program, initial,
        [&](Vnpu_vector& top) {
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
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
            std::cout << "PASS: ADD/MUL/COPY, dependent dispatch, zero count, 4096 elements, overlapping copy, in-place add and sentinels\n";
            return true;
        }, 30000);
    if(legacy_status)return legacy_status;
    // Gather 3x5 out of a strided matrix, then scatter to different
    // positions. Verify untouched gaps, high 16-bit strides, zero
    // dimensions, and dependent legacy COPY following the strided operations.
    initial.clear();expected.clear();program.clear();
    constexpr uint16_t gs=0x1003, tmp=0x2101, out=0x3007;
    constexpr uint16_t rows=3, cols=5, pitch=0x105, dst_pitch=0x10b;
    for(unsigned r=0;r<rows;++r)
        for(unsigned c=0;c<pitch;++c)
            add(gs+r*pitch+c,uint8_t(23+r*71+c*13));
    for(unsigned j=0;j<rows*cols+2;++j){
        initial.emplace_back(tmp-1+j,sentinel);
        expected.emplace_back(tmp-1+j,(j>0&&j<=rows*cols)?
          uint8_t(23+((j-1)/cols)*71+((j-1)%cols)*13):sentinel);
    }
    for(unsigned j=0;j<rows*dst_pitch+2;++j){
        initial.emplace_back(out-1+j,sentinel);
        unsigned off=j?j-1:0;
        expected.emplace_back(out-1+j,j&&off/dst_pitch<rows&&off%dst_pitch<cols?
          uint8_t(23+(off/dst_pitch)*71+(off%dst_pitch)*13):sentinel);
    }
    add(0x6a00,sentinel);add(0x6a01,sentinel);
    // Single row 16-bit stride values should not alter its byte sequence.
    initial.emplace_back(0x7a01,sentinel);expected.emplace_back(0x7a01,23);
    initial.emplace_back(0x7a02,sentinel);expected.emplace_back(0x7a02,36);
    initial.emplace_back(0x7a03,sentinel);expected.emplace_back(0x7a03,49);
    // Cross both physical depth-bank and 64-bit word boundaries;
    // all destination lanes must honor the byte strobe and preserve guards.
    constexpr uint16_t bank_src=0x4ffc, bank_dst=0x8ffd;
    for(unsigned r=0;r<2;++r)
        for(unsigned c=0;c<9;++c)
            add(bank_src+r*13+c,uint8_t(173+r*19+c*7));
    for(unsigned j=0;j<29;++j){
        unsigned off=j?j-1:0;
        initial.emplace_back(bank_dst-1+j,sentinel);
        expected.emplace_back(bank_dst-1+j,j&&off/17<2&&off%17<9?
            uint8_t(173+(off/17)*19+(off%17)*7):sentinel);
    }
    program={
        {OP_VEC_COPY2D,0,tmp,gs,0,rows,cols,pitch,cols},
        {OP_VEC_COPY2D,0,out,tmp,0,rows,cols,cols,dst_pitch},
        {OP_VEC_COPY2D,0,0x6a00,gs,0,0,cols,pitch,11},
        {OP_VEC_COPY2D,0,0x6a01,gs,0,rows,0,pitch,11},
        {OP_VEC_COPY2D,0,0x7a01,out,0,1,3,0xff00,0xff00},
        {OP_VEC_COPY,0,0x7b01,0x7a01,0,0,3},
        {OP_VEC_COPY2D,0,bank_dst,bank_src,0,2,9,13,17},
        {OP_END}
    };
    for(unsigned j=0;j<3;++j){initial.emplace_back(0x7b01+j,sentinel);expected.emplace_back(0x7b01+j,uint8_t(23+13*j));}
    return run_npu_program_test<Vnpu_vector>("copy2d",program,initial,
        [&](Vnpu_vector& top) {
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok=true;
            for(const auto& [addr,value]:expected)
                if(mem[addr]!=value){std::cerr<<"COPY2D mismatch at "<<addr<<'\n';ok=false;}
            if(ok)std::cout<<"PASS: COPY2D gather/scatter, strides, gaps, cross-bank byte lanes, zero dimensions and guards\n";
            return ok;
        },30000);
}
