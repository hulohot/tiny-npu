#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_softmax.h"
#include "Vnpu_softmax___024root.h"
#include "common/npu_program_test.h"
#include "common/softmax_reference.h"
int main(int argc,char** argv){
    Verilated::commandArgs(argc,argv);
    constexpr uint8_t guard=0xA5;
    std::vector<std::pair<uint16_t,uint8_t>> initial,expected;
    std::vector<Instruction> program;
    auto keep=[&](uint16_t a,uint8_t v){initial.emplace_back(a,v);expected.emplace_back(a,v);};
    auto add=[&](uint16_t base,unsigned m,unsigned n,bool causal,bool inplace,unsigned type){
        uint16_t dst=inplace?base:uint16_t(base+0x200);
        keep(base-1,guard);keep(base+m*n,guard);
        if(!inplace){keep(dst-1,guard);keep(dst+m*n,guard);}
        for(unsigned r=0;r<m;++r){
            std::vector<uint8_t> x(n);
            for(unsigned c=0;c<n;++c){
                int v=type==0?int((r*43+c*31)%256)-128:
                    type==1?(c%2?127:-128):type==2?0:((c==0)?-128:127);
                x[c]=uint8_t(v);initial.emplace_back(base+r*n+c,x[c]);
                if(!inplace){expected.emplace_back(base+r*n+c,x[c]);initial.emplace_back(dst+r*n+c,guard);}
            }
            auto y=softmax_reference(x,r,causal);
            for(unsigned c=0;c<n;++c)expected.emplace_back(dst+r*n+c,y[c]);
        }
        program.push_back({OP_SOFTMAX,uint8_t(causal),dst,base,0,uint16_t(m),uint16_t(n)});
    };
    add(0x1000,16,16,true,false,0);add(0x2000,16,16,false,true,1);
    add(0x3000,3,7,true,false,3);add(0x4000,2,16,false,false,2);add(0x5000,1,1,true,false,1);
    keep(0x6000,guard);keep(0x6001,guard);
    program.push_back({OP_SOFTMAX,0,0x6000,0x1000,0,1,0});
    program.push_back({OP_SOFTMAX,0,0x6000,0x1000,0,0,16});
    program.push_back({OP_SOFTMAX,0,0x6000,0x1000,0,1,17});
    // GEMM produces two rows of logits, softmax, then raw GEMM against V.
    constexpr uint16_t a=0x7000,b=0x7100,c=0x7200,p=0x7300,v=0x7400,o=0x7500;
    keep(a,1);keep(a+1,2);
    std::vector<int> bs={-16,8,32},vs={-7,13,5};
    for(unsigned i=0;i<3;++i){keep(b+i,uint8_t(bs[i]));keep(v+i,uint8_t(vs[i]));}
    for(unsigned r=0;r<2;++r){
        std::vector<uint8_t>x;
        for(unsigned i=0;i<3;++i){x.push_back(uint8_t((r+1)*bs[i]));expected.emplace_back(c+r*3+i,x.back());}
        auto prob=softmax_reference(x,r,true);
        int32_t sum=0;
        for(unsigned i=0;i<3;++i){expected.emplace_back(p+r*3+i,prob[i]);sum+=prob[i]*vs[i];}
        for(unsigned i=0;i<4;++i)expected.emplace_back(o+4*r+i,uint8_t(uint32_t(sum)>>(8*i)));
    }
    program.push_back({OP_GEMM,2,c,a,b,2,3,1,0x0100});
    program.push_back({OP_SOFTMAX,1,p,c,0,2,3});
    program.push_back({OP_GEMM,0,o,p,v,2,1,3,0});
    program.push_back({OP_END});
    return run_npu_program_test<Vnpu_softmax>("softmax",program,initial,[&](Vnpu_softmax& top){
        const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;for(auto [a,v]:expected)if(mem[a]!=v){if(++errors<=8)std::cerr<<"FAIL: SRAM["<<std::hex<<a<<"] expected "<<unsigned(v)<<" got "<<unsigned(mem[a])<<'\n';}
        if(errors)std::cerr<<std::dec<<errors<<" softmax byte mismatches\n";
        else std::cout<<"PASS: causal/unmasked Q4 softmax, 16x16, extrema, in-place, guards, GEMM -> softmax -> GEMM\n";
        return errors==0;
    },100000);
}
