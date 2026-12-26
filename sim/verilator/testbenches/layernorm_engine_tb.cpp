#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vlayernorm_engine.h"
#include "common/layernorm_reference.h"
static void tick(Vlayernorm_engine& dut){dut.clk=0;dut.eval();dut.clk=1;dut.eval();}
int main(int argc,char** argv){
    Verilated::commandArgs(argc,argv);
    Vlayernorm_engine dut;
    dut.rst_n=0;dut.start=0;dut.data_valid=0;dut.param_valid=0;dut.hidden_dim=0;dut.input_format=0;
    tick(dut);dut.rst_n=1;tick(dut);
    for(unsigned mode:{0u,1u,2u,4u,5u,6u,0u}) for(unsigned n:{0u,1u,4u,64u,64u}){
        dut.input_format=mode;
        dut.hidden_dim=n;dut.start=1;tick(dut);dut.start=0;
        if(n==0){if(!dut.done||dut.busy)return 1;tick(dut);continue;}
        std::vector<uint8_t>x(n),g(n),b(n);
        for(unsigned i=0;i<n;++i){
            x[i]=uint8_t(int(i*39%255)-127);g[i]=uint8_t(int(i*31%255)-127);b[i]=uint8_t(i*17);
            if(i%5==0){dut.data_valid=0;dut.param_valid=0;tick(dut);}
            dut.data_in=x[i];dut.gamma_in=g[i];dut.beta_in=b[i];dut.data_valid=1;dut.param_valid=1;tick(dut);
        }
        dut.data_valid=0;dut.param_valid=0;
        auto expected=layernorm_reference(x,g,b,(mode&3)==2?11:(mode&3)==1?10:4,bool(mode&4));
        unsigned count=0;bool done=false;
        for(unsigned cycles=0;cycles<200&&!done;++cycles){
            tick(dut);
            if(dut.out_valid){if(count>=n||dut.data_out!=expected[count]){std::cerr<<"FAIL: LayerNorm at "<<count<<'\n';return 1;}++count;}
            done=dut.done;
        }
        if(!done||count!=n||dut.busy)return 1;
        tick(dut);
    }
    std::cout<<"PASS: numerical LayerNorm and RMSNorm 0/1/4/64 elements, bubbles, repeated launches\n";
    dut.final();
}
