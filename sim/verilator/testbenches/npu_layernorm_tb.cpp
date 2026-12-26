#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_layernorm.h"
#include "Vnpu_layernorm___024root.h"
#include "common/npu_program_test.h"
#include "common/layernorm_reference.h"

// Independent integer reference. A binary-search square root uses 128-bit
// host arithmetic, rather than the RTL's 34-step restoring implementation.
static std::vector<uint8_t> wide_rms_reference(const std::vector<uint8_t>& x,
                                                const std::vector<uint8_t>& gamma) {
    using u128=unsigned __int128;
    uint64_t squares=0,n=x.size();
    for(auto v:x){int z=signed_code(v);squares+=z*z;}
    const u128 radicand=(u128(n)*squares<<32)+(u128(n)*n<<24);
    uint64_t lo=0,hi=uint64_t(1)<<34;
    while(lo+1<hi){uint64_t mid=(lo+hi)/2;if(u128(mid)*mid<=radicand)lo=mid;else hi=mid;}
    std::vector<uint8_t> result;
    for(unsigned i=0;i<x.size();i++){
        int64_t num=int64_t(signed_code(x[i]))*signed_code(gamma[i])*int64_t(n)*65536;
        uint64_t mag=num<0?uint64_t(-num):uint64_t(num),q=mag/lo,r=mag%lo;
        if(2*r>lo||(2*r==lo&&(q&1)))++q;
        result.push_back(uint8_t(std::clamp(num<0?-int64_t(q):int64_t(q),int64_t(-128),int64_t(127))));
    }
    return result;
}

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
    auto wide=[&](uint16_t src,uint16_t dst,uint16_t gaddr,unsigned rows,unsigned n,unsigned kind){
        std::vector<uint8_t> gamma(n);
        for(unsigned i=0;i<n;i++){gamma[i]=uint8_t(i%3==0?127:i%3==1?-128:16);keep(gaddr+i,gamma[i]);}
        keep(gaddr-1,guard);keep(gaddr+n,guard);
        keep(src-1,guard);keep(src+rows*n,guard);
        if(src!=dst){keep(dst-1,guard);keep(dst+rows*n,guard);}
        for(unsigned row=0;row<rows;row++){
            std::vector<uint8_t> x(n);
            for(unsigned i=0;i<n;i++){
                int v=kind==1?-128:kind==2?0:row==1?(i==0?-128:0):int((i*29+row*17)%256)-128;
                x[i]=uint8_t(v);initial.emplace_back(src+row*n+i,x[i]);
                if(src!=dst){expected.emplace_back(src+row*n+i,x[i]);initial.emplace_back(dst+row*n+i,guard);}
            }
            auto y=wide_rms_reference(x,gamma);
            for(unsigned i=0;i<n;i++)expected.emplace_back(dst+row*n+i,y[i]);
        }
        program.push_back({OP_LAYERNORM,4,dst,src,gaddr,uint16_t(rows),uint16_t(n),0,0});
    };
    wide(0x7000,0x7800,0x8000,2,896,0); // true Qwen hidden width, saturation
    wide(0x9000,0x9000,0x9500,1,1024,1); // maximum square sum/root, in-place
    wide(0xA000,0xA100,0xA200,1,65,2); // all zero row / odd width / epsilon
    program.push_back({OP_LAYERNORM,4,0x6000,0x7000,0x8000,1,0});
    program.push_back({OP_LAYERNORM,4,0x6000,0x7000,0x8000,0,896});
    program.push_back({OP_LAYERNORM,4,0x6000,0x7000,0x8000,1,1025});
    program.push_back({OP_LAYERNORM,5,0x6000,0x7000,0x8000,1,896}); // wide mixed precision unsupported
    program.push_back({OP_LAYERNORM,4,0x7001,0x7000,0x8000,1,896}); // shifted overlap rejected
    program.push_back({OP_LAYERNORM,4,0x8001,0x7000,0x8000,1,896}); // gamma overwrite rejected
    program.push_back({OP_END});
    return run_npu_program_test<Vnpu_layernorm>("layernorm",program,initial,[&](Vnpu_layernorm& top){
        const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;
        for(auto [a,v]:expected)if(mem[a]!=v){
            if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<a<<"] expected "<<unsigned(v)<<" got "<<unsigned(mem[a])<<'\n';
        }
        if(errors)std::cerr<<std::dec<<errors<<" LayerNorm mismatches\n";
        else std::cout<<"PASS: small LayerNorm plus two-pass wide RMSNorm, 65/896/1024 dims, extrema/zero/saturation, in-place, guards and rejected invalid launches\n";
        return errors==0;
    },200000);
}
