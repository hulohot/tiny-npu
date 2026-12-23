// Independent numerical golden model for top-level GEMM microcode.
// Output checks cover signed operands, tiles in M/N/K, transpose, raw INT32,
// requantization, accumulation, zero dimensions and out-of-range guards.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_gemm.h"
#include "Vnpu_gemm___024root.h"
#include "common/npu_program_test.h"

struct Case {
    uint16_t m, k, n, a, b, c;
    bool transpose, requant, accumulate;
    uint8_t scale, shift;
};
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    const std::vector<Case> cases = {
        {3,5,2,0x100,0x200,0x300,false,false,false,1,0},
        {17,19,18,0x1000,0x2000,0x3000,false,false,true,1,0},
        {5,17,19,0x4000,0x5000,0x6000,true,true,true,3,4},
        {1,1,2,0x7000,0x7100,0x7200,false,true,false,5,0},
        {2,0,3,0x7300,0x7400,0x7500,false,false,false,1,0},
        {0,3,2,0x7600,0x7700,0x7800,false,true,false,1,0},
        {2,3,0,0x7900,0x7A00,0x7B00,false,true,false,1,0},
        {1,1,1,0x7C00,0x7D00,0x7E00,false,true,false,255,63}
    };
    constexpr uint8_t sentinel = 0xA5;
    std::vector<std::pair<uint16_t,uint8_t>> initial, expected;
    std::vector<Instruction> program;
    auto preserve = [&](uint16_t addr, uint8_t val) {
        initial.emplace_back(addr,val); expected.emplace_back(addr,val);
    };
    for (size_t ci=0; ci<cases.size(); ++ci) {
        const auto& t=cases[ci];
        std::vector<int> a(t.m*t.k), b(t.k*t.n);
        for (unsigned i=0; i<a.size(); ++i) {
            a[i]=ci==3 ? -128 : int((i*13+ci*7)%31)-15;
            preserve(t.a+i,uint8_t(a[i]));
        }
        for (unsigned k=0;k<t.k;++k) for(unsigned j=0;j<t.n;++j) {
            int v=ci==3 ? (j==0 ? -128 : 127) : int((k*7+j*11+ci*5)%27)-13;
            b[k*t.n+j]=v;
            preserve(t.b+(t.transpose ? j*t.k+k : k*t.n+j),uint8_t(v));
        }
        unsigned stride=t.requant ? 1 : 4;
        preserve(t.c-1,sentinel); preserve(t.c+t.m*t.n*stride,sentinel);
        for (unsigned i=0;i<t.m;++i) for(unsigned j=0;j<t.n;++j) {
            unsigned off=(i*t.n+j)*stride;
            int32_t prev=t.accumulate ? int((i*3+j*5)%15)-7 : 0;
            int32_t sum=prev;
            for(unsigned k=0;k<t.k;++k) sum+=a[i*t.k+k]*b[k*t.n+j];
            uint32_t prev_bits=uint32_t(prev), result=uint32_t(sum);
            if(t.requant) {
                int64_t scaled=int64_t(sum)*t.scale;
                if(t.shift>=63) scaled=0;
                else if(t.shift) {
                    scaled+=int64_t(1)<<(t.shift-1);
                    const int64_t divisor=int64_t(1)<<t.shift;
                    // Floor division independent of implementation-defined signed shifts.
                    scaled=scaled>=0 ? scaled/divisor : -((-scaled+divisor-1)/divisor);
                }
                result=uint8_t(std::clamp<int64_t>(scaled,-128,127));
            }
            for(unsigned byte=0;byte<stride;++byte) {
                initial.emplace_back(t.c+off+byte,t.accumulate ? uint8_t(prev_bits>>(8*byte)) : sentinel);
                expected.emplace_back(t.c+off+byte,uint8_t(result>>(8*byte)));
            }
        }
        uint8_t flags=(t.transpose?1:0)|(t.requant?2:0)|(t.accumulate?4:0);
        program.push_back({OP_GEMM,flags,t.c,t.a,t.b,t.m,t.n,t.k,uint16_t((t.scale<<8)|t.shift)});
    }
    program.push_back({OP_END});
    return run_npu_program_test<Vnpu_gemm>("gemm",program,initial,
        [&](Vnpu_gemm& top) {
            const auto& mem=top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
            unsigned errors=0;
            for(const auto& [addr,value]:expected) if(mem[addr]!=value) {
                if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<addr<<"] expected "<<unsigned(value)<<" got "<<unsigned(mem[addr])<<'\n';
            }
            if(errors) std::cerr<<std::dec<<errors<<" GEMM SRAM byte mismatches\n";
            else std::cout<<"PASS: signed GEMM, 17x19x18 tiled, transpose, INT32/INT8, accumulate, zeros and guards\n";
            return errors==0;
        }, 100000);
}
