#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_layernorm.h"
#include "Vnpu_layernorm___024root.h"
#include "common/npu_program_test.h"
#include "common/layernorm_reference.h"

int main(int argc,char** argv) {
    Verilated::commandArgs(argc,argv);
    constexpr uint8_t guard=0xA5;
    std::vector<std::pair<uint16_t,uint8_t>> initial, expected;
    std::vector<Instruction> program;
    auto keep=[&](uint16_t a,uint8_t v){initial.emplace_back(a,v);expected.emplace_back(a,v);};
    auto add=[&](uint16_t base,unsigned rows,unsigned n,bool inplace,unsigned type){
        uint16_t src=base, dst=inplace?src:uint16_t(base+0x300),
                 gamma=base+0x600,beta=base+0x700;
        std::vector<uint8_t> g(n),b(n);
        for(unsigned i=0;i<n;++i){
            g[i]=uint8_t(type==1?127:int((i*37)%255)-127);
            b[i]=uint8_t(int((i*13)%127)-63);
            keep(gamma+i,g[i]);keep(beta+i,b[i]);
        }
        keep(src-1,guard);keep(src+rows*n,guard);
        if(!inplace){keep(dst-1,guard);keep(dst+rows*n,guard);}
        for(unsigned row=0;row<rows;++row){
            std::vector<uint8_t> x(n);
            for(unsigned i=0;i<n;++i){
                int v=type==2? -99 : type==1?(i%2?-128:127):
                    type==3? (i==0?-127:-128): int((row*41+i*29)%251)-125;
                x[i]=uint8_t(v);
                initial.emplace_back(src+row*n+i,x[i]);
                if(!inplace) {expected.emplace_back(src+row*n+i,x[i]);initial.emplace_back(dst+row*n+i,guard);}
            }
            auto y=layernorm_reference(x,g,b);
            for(unsigned i=0;i<n;++i)expected.emplace_back(dst+row*n+i,y[i]);
        }
        program.push_back({OP_LAYERNORM,0,dst,src,gamma,uint16_t(rows),uint16_t(n),0,beta});
    };
    add(0x1000,3,64,false,0); // real full width and multiple rows
    add(0x2000,2,64,true,1);  // extreme variance and saturation, in-place
    add(0x3000,1,7,false,2);  // uniform input -> beta
    add(0x4000,1,64,false,3); // sub-code variance around -128
    add(0x5000,1,1,false,0);
    keep(0x6000,guard); keep(0x6001,guard);
    program.push_back({OP_LAYERNORM,0,0x6000,0x1000,0x1600,1,0,0,0x1700});
    program.push_back({OP_LAYERNORM,0,0x6000,0x1000,0x1600,0,64,0,0x1700});
    program.push_back({OP_LAYERNORM,0,0x6000,0x1000,0x1600,1,65,0,0x1700});
    program.push_back({OP_END});
    return run_npu_program_test<Vnpu_layernorm>("layernorm",program,initial,[&](Vnpu_layernorm& top){
        const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;
        for(auto [a,v]:expected)if(mem[a]!=v){
            if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<a<<"] expected "<<unsigned(v)<<" got "<<unsigned(mem[a])<<'\n';
        }
        if(errors)std::cerr<<std::dec<<errors<<" LayerNorm mismatches\n";
        else std::cout<<"PASS: multi-row signed Q4 LayerNorm, 64/1/0 dims, extrema, affine, in-place, guards\n";
        return errors==0;
    },100000);
}
