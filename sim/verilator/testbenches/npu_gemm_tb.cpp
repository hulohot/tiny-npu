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
        {3,0,7,0xB300,0xB400,0xB500,true,true,true,11,3},
        {3,17,9,0xC003,0xC105,0xC300,true,false,false,1,0},
        {3,17,9,0xD007,0xD102,0xD300,false,true,false,3,4}
    };
    constexpr uint8_t sentinel = 0xA5;
    std::vector<std::pair<uint16_t,uint8_t>> initial, expected;
    std::vector<Instruction> program;
    // Each logical operand region is loaded once per corresponding tile.
    // Requests consume only valid lanes of their aligned words.
    uint64_t expected_a_reads=0, expected_b_reads=0;
    uint64_t a_captures=0, b_captures=0;
    // Independent expected transaction streams in tile order, with
    // row boundaries retained to assert consecutive read edges.
    struct Read { uint16_t addr; bool a, first; };
    std::vector<Read> read_expected;
    std::vector<std::pair<uint16_t,bool>> read_actual;
    std::vector<unsigned> read_cycles;
    std::vector<uint16_t> write_expected, write_actual;
    unsigned measured_edge=0;
    bool unexpected_read=false;
    auto preserve = [&](uint16_t addr, uint8_t val) {
        initial.emplace_back(addr,val); expected.emplace_back(addr,val);
    };
    for (size_t ci=0; ci<cases.size(); ++ci) {
        const auto& t=cases[ci];
        // Logical rows are gathered in maximal chunks that never cross
        // either a word or a tile boundary. Check the first consumed byte
        // address of each requested word, in order, and every result byte.
        auto chunks=[&](unsigned addr,unsigned count,bool a) {
            bool first=true;
            while(count) {
                unsigned n=std::min(count,8-(addr&7));
                read_expected.push_back({uint16_t(addr),a,first});
                if(a)++expected_a_reads;else++expected_b_reads;
                first=false;addr+=n;count-=n;
            }
        };
        for(unsigned mb=0;mb<t.m;mb+=16)
            for(unsigned nb=0;nb<t.n;nb+=16)
                for(unsigned kb=0;kb<t.k;kb+=16) {
                    if(t.transpose) {
                        for(unsigned j=nb;j<std::min<unsigned>(nb+16,t.n);++j)
                            chunks(t.b+j*t.k+kb,std::min<unsigned>(16,t.k-kb),false);
                    } else {
                        for(unsigned k=kb;k<std::min<unsigned>(kb+16,t.k);++k)
                            chunks(t.b+k*t.n+nb,std::min<unsigned>(16,t.n-nb),false);
                    }
                    for(unsigned i=mb;i<std::min<unsigned>(mb+16,t.m);++i)
                        chunks(t.a+i*t.k+kb,std::min<unsigned>(16,t.k-kb),true);
                }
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
        // Result writes are in output-tile order, then row/column and
        // byte order. The registered writeback stages must never emit a
        // stale/duplicated byte or advance before a previous value read.
        for(unsigned mb=0;mb<t.m;mb+=16)
            for(unsigned nb=0;nb<t.n;nb+=16)
                for(unsigned i=mb;i<std::min<unsigned>(mb+16,t.m);++i)
                    for(unsigned j=nb;j<std::min<unsigned>(nb+16,t.n);++j)
                        for(unsigned byte=0;byte<stride;++byte)
                            write_expected.push_back(uint16_t(t.c+(i*t.n+j)*stride+byte));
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
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            unsigned errors=0;
            for(const auto& [addr,value]:expected) if(mem[addr]!=value) {
                if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<addr<<"] expected "<<unsigned(value)<<" got "<<unsigned(mem[addr])<<'\n';
            }
            if(errors) std::cerr<<std::dec<<errors<<" GEMM SRAM byte mismatches\n";
            else std::cout<<"PASS: signed GEMM, irregular multi-tiles, transpose, INT32/INT8, wraparound, K=0, accumulate and guards\n";
            return errors==0;
        }, 200000, {}, {}, 0xF600,
        [&](Vnpu_gemm& top) {
            auto& root=*top.rootp;
            unsigned state=root.npu_top__DOT__gemm__DOT__state;
            a_captures+=state==6;
            b_captures+=state==3;
            if(root.npu_top__DOT__gemm_rd_en) {
                if(state==2 || state==3 || state==5 || state==6) {
                    read_actual.emplace_back(root.npu_top__DOT__gemm_rd_addr,state==5 || state==6);
                    read_cycles.push_back(measured_edge);
                } else if(state!=10) unexpected_read=true; // PREV_REQ
            }
            if(root.npu_top__DOT__gemm_wr_en)
                write_actual.push_back(root.npu_top__DOT__gemm_wr_addr);
            ++measured_edge;
        });
    if(status) return status;
    bool correct=write_actual==write_expected && !unexpected_read && a_captures==expected_a_reads && b_captures==expected_b_reads &&
        read_expected.size()==read_actual.size() && read_expected.size()==expected_a_reads+expected_b_reads;
    for(size_t i=0;i<read_expected.size() && i<read_actual.size();++i) {
        const auto& e=read_expected[i];
        correct &= read_actual[i]==std::make_pair(e.addr,e.a);
        if(!e.first) correct &= i>0 && read_cycles[i]==read_cycles[i-1]+1;
    }
    if(!correct) {
        std::cerr<<"FAIL: GEMM operand read or ordered result write address/count/timing mismatch\n";
        return 1;
    }
    std::cout<<"PASS: "<<a_captures<<" A and "<<b_captures<<" B operand word chunks, exact addresses and consecutive within-row reads\n";
    std::cout<<"PASS: "<<write_actual.size()<<" exact ordered tiled output-byte writes and guards\n";
    // Two separate reductions in one program: the second must reset the
    // earlier positive maximum, and compare signed negative scores.
    // First tile's dst is intentionally untouched until SELECT_LAST.
    std::vector<Instruction> selection={
        {OP_GEMM,0x19,0x380,0x100,0x200,1,2,1,40000},
        {OP_GEMM,0x29,0x380,0x100,0x210,1,2,1,40002},
        {OP_GEMM,0x39,0x388,0x100,0x220,1,2,1,50000},
        {OP_END}
    };
    std::vector<std::pair<uint16_t,uint8_t>> seed={
        {0x100,1},{0x200,4},{0x201,9},{0x210,9},{0x211,1},
        {0x220,uint8_t(-8)},{0x221,uint8_t(-2)}
    };
    for(uint16_t a=0x37F;a<=0x38C;++a)seed.emplace_back(a,0xA5);
    status=run_npu_program_test<Vnpu_gemm>("selection",selection,seed,
        [&](Vnpu_gemm& top){
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok=true;
            for(unsigned i=0;i<4;++i){
                ok &= mem[0x380+i]==uint8_t(40001u>>(8*i));
                ok &= mem[0x388+i]==uint8_t(50001u>>(8*i));
            }
            for(unsigned a:{0x37F,0x384,0x385,0x386,0x387,0x38C})ok &= mem[a]==0xA5;
            if(ok)std::cout<<"PASS: repeated selection reset, signed scores, ties and high token IDs\n";
            return ok;
        },200000);
    if(status) return status;
    // One aligned 8-element dot per row: prove full-rate read and
    // write streams even when each successive word terminates a row.
    // A dependent copy consumes the final quantized byte after drain.
    constexpr unsigned fast_n=17, fast_k=8;
    constexpr uint16_t fa=0x1000, fb=0x2000, fc=0x3000, fd=0x3100;
    seed.clear(); expected.clear();
    int act[fast_k]={-128,127,-7,8,3,-3,15,-16};
    for(unsigned k=0;k<fast_k;k++) seed.emplace_back(fa+k,uint8_t(act[k]));
    for(unsigned n=0;n<fast_n;n++) {
        int64_t sum=0;
        for(unsigned k=0;k<fast_k;k++){
            int w=int((n*29+k*53)%256)-128;
            seed.emplace_back(fb+n*fast_k+k,uint8_t(w));
            sum+=act[k]*w;
        }
        int64_t scaled=sum*3+128;
        scaled=scaled>=0 ? scaled/256 : -((-scaled+255)/256);
        uint8_t result=uint8_t(std::clamp<int64_t>(scaled,-128,127));
        seed.emplace_back(fc+n,sentinel); seed.emplace_back(fd+n,sentinel);
        expected.emplace_back(fc+n,result); expected.emplace_back(fd+n,result);
    }
    for(uint16_t g:{uint16_t(fc-1),uint16_t(fc+fast_n),uint16_t(fd-1),uint16_t(fd+fast_n)})
        {seed.emplace_back(g,sentinel);expected.emplace_back(g,sentinel);}
    std::vector<Instruction> fast_program={
        {OP_GEMM,3,fc,fa,fb,1,fast_n,fast_k,0x0308},
        {OP_VEC_COPY,0,fd,fc,0,0,fast_n},
        {OP_END}
    };
    std::vector<std::pair<uint16_t,unsigned>> weights, writes;
    unsigned edge=0;
    status=run_npu_program_test<Vnpu_gemm>("fast_pipeline",fast_program,seed,
        [&](Vnpu_gemm& top){
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok=true;
            for(const auto& [addr,value]:expected)
                if(mem[addr]!=value){std::cerr<<"fast GEMV byte/guard mismatch at "<<addr<<'\n';ok=false;}
            return ok;
        },200000,{}, {},0xF600,[&](Vnpu_gemm& top){
            auto& r=*top.rootp;
            if(r.npu_top__DOT__gemm_rd_en && r.npu_top__DOT__gemm_rd_addr>=fb &&
                  r.npu_top__DOT__gemm_rd_addr<fb+fast_n*fast_k)
                weights.emplace_back(r.npu_top__DOT__gemm_rd_addr,edge);
            if(r.npu_top__DOT__gemm_wr_en)
                writes.emplace_back(r.npu_top__DOT__gemm_wr_addr,edge);
            ++edge;
        });
    if(status) return status;
    bool stream=weights.size()==fast_n && writes.size()==fast_n;
    for(unsigned n=0;n<fast_n && n<weights.size() && n<writes.size();n++){
        stream &= weights[n].first==fb+n*fast_k && writes[n].first==fc+n;
        if(n) stream &= weights[n].second==weights[n-1].second+1 &&
                        writes[n].second==writes[n-1].second+1;
    }
    if(!stream){std::cerr<<"FAIL: GEMV pipeline read/write stream not one row per cycle\n";return 1;}
    std::cout<<"PASS: 17 consecutive GEMV dot rows, full-rate reads/writes, exact rounded outputs, final drain/dependent copy\n";
    return 0;

}
