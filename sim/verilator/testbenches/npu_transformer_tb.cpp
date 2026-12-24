// End-to-end synthetic pre-norm single-head causal transformer block.
// All operands arrive through AXI DMA; all arithmetic is performed by RTL.
// Reference runs independently on host and never supplies intermediate SRAM data.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <verilated.h>
#include "Vnpu_transformer.h"
#include "Vnpu_transformer___024root.h"
#include "common/npu_program_test.h"
#include "common/axi_memory.h"
#include "common/layernorm_reference.h"
#include "common/gelu_reference.h"
#include "common/softmax_reference.h"

using Bytes=std::vector<uint8_t>;
constexpr unsigned M=4,D=4,F=8;
constexpr uint8_t guard=0xA5;
static uint8_t sat(int v){return uint8_t(std::clamp(v,-128,127));}
static Bytes codes(std::initializer_list<int> x){Bytes y;for(int v:x)y.push_back(uint8_t(v));return y;}
static Bytes weights(unsigned count,unsigned seed){
    Bytes x;
    for(unsigned i=0;i<count;++i)x.push_back(uint8_t(int((i*19+seed*13+i*i*3)%35)-17));
    return x;
}
// Independent mathematical reference; matrix multiply with documented
// signed INT8 and positive multiplier/shift, round-half-up then saturate.
static Bytes matmul(const Bytes&a,const Bytes&b,unsigned m,unsigned n,unsigned k,
                    unsigned scale,unsigned shift,bool transpose=false){
    Bytes y;
    for(unsigned i=0;i<m;++i)for(unsigned j=0;j<n;++j){
        int sum=0;
        for(unsigned l=0;l<k;++l)sum+=signed_code(a.at(i*k+l))*signed_code(b.at(transpose?j*k+l:l*n+j));
        double scaled=std::ldexp(double(sum)*scale,-int(shift));
        y.push_back(sat(int(std::floor(scaled+0.5))));
    }
    return y;
}
static Bytes norm(const Bytes&x,const Bytes&g,const Bytes&b){
    Bytes y;for(unsigned r=0;r<M;++r){
        auto v=layernorm_reference(Bytes(x.begin()+r*D,x.begin()+(r+1)*D),g,b);
        y.insert(y.end(),v.begin(),v.end());
    }return y;
}
static Bytes softmax(const Bytes&x){
    Bytes y;for(unsigned r=0;r<M;++r){
        auto v=softmax_reference(Bytes(x.begin()+r*M,x.begin()+(r+1)*M),r,true);
        y.insert(y.end(),v.begin(),v.end());
    }return y;
}
static Bytes plus(const Bytes&a,const Bytes&b){
    Bytes y;for(unsigned i=0;i<a.size();++i)y.push_back(sat(signed_code(a[i])+signed_code(b.at(i))));return y;
}

struct Tensor{std::string name;uint16_t addr;Bytes value;};
struct Fixture {
    std::vector<Tensor> tensors;
    std::vector<std::pair<uint16_t,uint8_t>> initial;
    std::vector<Instruction> program;
    AxiMemory bus;
    std::vector<uint32_t> expected_reads;
    uint16_t next=0x100;
    Tensor alloc(std::string name,const Bytes&val,bool load=false){
        uint16_t addr=next; next+=0x100;
        Tensor t{std::move(name),addr,val};tensors.push_back(t);
        initial.emplace_back(addr-1,guard);initial.emplace_back(addr+val.size(),guard);
        for(unsigned i=0;i<val.size();++i)initial.emplace_back(addr+i,guard);
        if(load){
            const uint32_t ext=0x12340003u+addr;
            for(unsigned i=0;i<val.size();++i){bus.mem[ext+i]=val[i];expected_reads.push_back(ext+i);}
            program.push_back({OP_DMA_LOAD,0,addr,uint16_t(ext),0,uint16_t(val.size()),0,0,uint16_t(ext>>16)});
        }
        return t;
    }
    Tensor gemm(std::string name,const Tensor&a,const Tensor&b,unsigned m,unsigned n,unsigned k,
                unsigned scale=1,unsigned shift=4,bool transpose=false){
        auto t=alloc(std::move(name),matmul(a.value,b.value,m,n,k,scale,shift,transpose));
        program.push_back({OP_GEMM,uint8_t(transpose?3:2),t.addr,a.addr,b.addr,uint16_t(m),uint16_t(n),uint16_t(k),uint16_t((scale<<8)|shift)});
        return t;
    }
    Tensor ln(std::string name,const Tensor&x,const Tensor&g,const Tensor&b){
        auto t=alloc(std::move(name),norm(x.value,g.value,b.value));
        program.push_back({OP_LAYERNORM,0,t.addr,x.addr,g.addr,M,D,0,b.addr});return t;
    }
    Tensor add(std::string name,const Tensor&a,const Tensor&b){
        auto t=alloc(std::move(name),plus(a.value,b.value));
        program.push_back({OP_VEC_ADD,0,t.addr,a.addr,b.addr,0,uint16_t(t.value.size())});return t;
    }
};

static int run_block(const char*name,bool perturb,Bytes&actual){
    Fixture f;
    Bytes input=codes({-22,7,13,-4, 18,-17,3,11, 8,24,-15,-6, -12,14,5,27});
    if(perturb){input[12]=54;input[13]=uint8_t(-47);input[14]=19;input[15]=uint8_t(-29);}
    auto x=f.alloc("input",input,true);
    auto g1=f.alloc("ln1.gamma",codes({16,15,19,13}),true),b1=f.alloc("ln1.beta",codes({-2,1,0,3}),true);
    auto g2=f.alloc("ln2.gamma",codes({14,17,16,18}),true),b2=f.alloc("ln2.beta",codes({1,-3,2,0}),true);
    auto wq=f.alloc("Wq",weights(D*D,1),true),wk=f.alloc("Wk",weights(D*D,2),true);
    auto wv=f.alloc("Wv",weights(D*D,3),true),wo=f.alloc("Wo",weights(D*D,4),true);
    auto w1=f.alloc("Wff1",weights(D*F,5),true),w2=f.alloc("Wff2",weights(F*D,6),true);
    auto n=f.ln("ln1",x,g1,b1);
    auto q=f.gemm("Q",n,wq,M,D,D),k=f.gemm("K",n,wk,M,D,D),v=f.gemm("V",n,wv,M,D,D);
    // Q4 * Q4 -> Q4 with attention scale 1/sqrt(D)=1/2: divide by 32.
    auto logits=f.gemm("scaled QKt",q,k,M,M,D,1,5,true);
    auto p=f.alloc("causal probabilities",softmax(logits.value));
    f.program.push_back({OP_SOFTMAX,1,p.addr,logits.addr,0,M,M});
    // Q4 values weighted by probability code/127, approximate 1/127
    // with the representable multiplier 129/16384 (relative error < 0.01%).
    auto context=f.gemm("attention context",p,v,M,D,M,129,14);
    auto proj=f.gemm("attention projection",context,wo,M,D,D);
    auto r1=f.add("residual1",proj,x);
    auto n2=f.ln("ln2",r1,g2,b2);
    auto expand=f.gemm("FFN expansion",n2,w1,M,F,D);
    Bytes activated;for(auto b:expand.value)activated.push_back(gelu_reference(b));
    auto gelu=f.alloc("GELU",activated);
    f.program.push_back({OP_GELU,0,gelu.addr,expand.addr,0,0,uint16_t(activated.size())});
    auto contract=f.gemm("FFN contraction",gelu,w2,M,D,F);
    auto out=f.add("block output",contract,r1);
    // Guard against vacuous numerical examples.
    if(out.value==x.value||context.value==Bytes(M*D,0)||expand.value==gelu.value||
       p.value[2*M]==p.value[2*M+1])throw std::runtime_error("Degenerate golden fixture");

    constexpr uint32_t external_out=0xABCDFFFD;
    for(unsigned i=0;i<M*D;++i)f.bus.mem[external_out+i]=guard;
    f.bus.mem[external_out-1]=f.bus.mem[external_out+M*D]=guard;
    f.program.push_back({OP_DMA_STORE,0,uint16_t(external_out),out.addr,0,M*D,0,0,uint16_t(external_out>>16)});
    f.program.push_back({OP_END});
    return run_npu_program_test<Vnpu_transformer>(name,f.program,f.initial,[&](Vnpu_transformer&top){
        const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;
        for(const auto&t:f.tensors){
            for(unsigned i=0;i<t.value.size();++i)if(mem[t.addr+i]!=t.value[i]){
                if(++errors<=12)std::cerr<<"FAIL "<<t.name<<"["<<i<<"] expected "<<signed_code(t.value[i])<<" got "<<signed_code(mem[t.addr+i])<<'\n';
            }
            if(mem[t.addr-1]!=guard||mem[t.addr+t.value.size()]!=guard){
                ++errors;std::cerr<<"FAIL "<<t.name<<" guards\n";
            }
        }
        bool ok=!errors&&!f.bus.failed&&f.bus.reads==f.expected_reads&&f.bus.writes.size()==M*D;
        for(unsigned i=0;i<M*D;++i){
            actual.push_back(f.bus.mem[external_out+i]);ok &= actual.back()==out.value[i];
            if(i<f.bus.writes.size())ok &= f.bus.writes[i]==external_out+i;
        }
        ok &= f.bus.mem[external_out-1]==guard&&f.bus.mem[external_out+M*D]==guard;
        if(ok) std::cout<<"PASS: "<<f.tensors.size()<<" tensors, guards, DMA load/store and full block\n";
        else std::cerr<<"FAIL: "<<errors<<" SRAM mismatches or DMA error\n";
        return ok;
    },100000,[&](Vnpu_transformer&top,unsigned cycle){f.bus.step(top,cycle);});
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    Bytes base,perturbed;
    if(run_block("transformer_base",false,base)||run_block("transformer_future",true,perturbed))return 1;
    if(!std::equal(base.begin(),base.begin()+3*D,perturbed.begin())||
       std::equal(base.begin()+3*D,base.end(),perturbed.begin()+3*D)){
        std::cerr<<"FAIL: future-token perturbation should preserve prefix but change final token\n";return 1;
    }
    std::cout<<"PASS: future-token perturbation preserves earlier RTL outputs\n";
}
