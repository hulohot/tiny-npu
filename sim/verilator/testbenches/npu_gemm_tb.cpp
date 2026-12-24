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
        {1,1,1,0x7C00,0x7D00,0x7E00,false,true,false,255,63},
        // 3 M tiles, 3 K tiles, 2 N tiles and full-range signed input.
        {33,35,17,0x8000,0x9000,0xA000,true,false,true,1,0},
        {4,0,5,0xB000,0xB100,0xB200,false,false,true,1,0},
        {3,0,7,0xB300,0xB400,0xB500,true,true,true,11,3}
    };
    constexpr uint8_t sentinel = 0xA5;
    std::vector<std::pair<uint16_t,uint8_t>> initial, expected;
    std::vector<Instruction> program;
    // Each real B byte is loaded once per M tile, each real A byte
    // once per N tile. Neither request nor capture should walk padding.
    uint64_t expected_a_reads=0, expected_b_reads=0;
    uint64_t a_requests=0, a_captures=0, b_requests=0, b_captures=0;
    auto preserve = [&](uint16_t addr, uint8_t val) {
        initial.emplace_back(addr,val); expected.emplace_back(addr,val);
    };
    for (size_t ci=0; ci<cases.size(); ++ci) {
        const auto& t=cases[ci];
        expected_a_reads+=uint64_t((unsigned(t.n)+15)/16)*t.m*t.k;
        expected_b_reads+=uint64_t((unsigned(t.m)+15)/16)*t.k*t.n;
        std::vector<int> a(t.m*t.k), b(t.k*t.n);
        for (unsigned i=0; i<a.size(); ++i) {
            a[i]=ci==3 ? -128 : (ci==8 ? int((i*131+ci*73)%256)-128 : int((i*13+ci*7)%31)-15);
            preserve(t.a+i,uint8_t(a[i]));
        }
        for (unsigned k=0;k<t.k;++k) for(unsigned j=0;j<t.n;++j) {
            int v=ci==3 ? (j==0 ? -128 : 127) : (ci==8 ? int((k*137+j*71+ci*13)%256)-128 : int((k*7+j*11+ci*5)%27)-13);
            b[k*t.n+j]=v;
            preserve(t.b+(t.transpose ? j*t.k+k : k*t.n+j),uint8_t(v));
        }
        unsigned stride=t.requant ? 1 : 4;
        preserve(t.c-1,sentinel); preserve(t.c+t.m*t.n*stride,sentinel);
        for (unsigned i=0;i<t.m;++i) for(unsigned j=0;j<t.n;++j) {
            unsigned off=(i*t.n+j)*stride;
            int32_t prev=t.accumulate ? int((i*3+j*5)%15)-7 : 0;
            uint32_t prev_bits=uint32_t(prev);
            if(ci==8) prev_bits=((i+j)&1) ? 0x7fffffffu : 0x80000000u;
            // Hardware accumulation wraps modulo 2^32. Avoid C++
            // signed overflow, including when the existing C is extreme.
            uint32_t sum=prev_bits;
            for(unsigned k=0;k<t.k;++k) sum+=uint32_t(a[i*t.k+k]*b[k*t.n+j]);
            uint32_t result=sum;
            if(t.requant) {
                int64_t signed_sum=(sum&0x80000000u) ? int64_t(sum)-0x100000000LL : int64_t(sum);
                int64_t scaled=signed_sum*t.scale;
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
    int status=run_npu_program_test<Vnpu_gemm>("gemm",program,initial,
        [&](Vnpu_gemm& top) {
            const auto& mem=top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
            unsigned errors=0;
            for(const auto& [addr,value]:expected) if(mem[addr]!=value) {
                if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<addr<<"] expected "<<unsigned(value)<<" got "<<unsigned(mem[addr])<<'\n';
            }
            if(errors) std::cerr<<std::dec<<errors<<" GEMM SRAM byte mismatches\n";
            else std::cout<<"PASS: signed GEMM, irregular multi-tiles, transpose, INT32/INT8, wraparound, K=0, accumulate and guards\n";
            return errors==0;
        }, 200000, {}, {}, 0xF600,
        [&](Vnpu_gemm& top) {
            switch(top.rootp->npu_top__DOT__gemm__DOT__state) {
                case 2: ++b_requests; break; // B_REQ
                case 3: ++b_captures; break; // B_CAPTURE
                case 5: ++a_requests; break; // A_REQ
                case 6: ++a_captures; break; // A_CAPTURE
                default: break;
            }
        });
    if(status) return status;
    if(a_requests!=expected_a_reads || a_captures!=expected_a_reads ||
       b_requests!=expected_b_reads || b_captures!=expected_b_reads) {
        std::cerr<<"FAIL: GEMM operand traversal did not match valid tile extents\n";
        return 1;
    }
    std::cout<<"PASS: "<<a_requests<<" A and "<<b_requests<<" B real operand bytes, no padding traversal\n";
    return 0;
}
