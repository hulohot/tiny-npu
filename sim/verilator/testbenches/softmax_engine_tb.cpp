#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vsoftmax_engine.h"
#include "common/softmax_reference.h"
static void tick(Vsoftmax_engine& dut){dut.clk=0;dut.eval();dut.clk=1;dut.eval();}
int main(int argc,char** argv){
    Verilated::commandArgs(argc,argv);Vsoftmax_engine dut;
    dut.rst_n=0;dut.start=0;dut.data_valid=0;dut.seq_len=0;dut.causal_mask=0;dut.row_in=0;
    tick(dut);dut.rst_n=1;tick(dut);
    for(unsigned n:{0u,1u,2u,16u,16u})for(bool causal:{false,true}){
        unsigned row=causal?5:15;dut.row_in=row;dut.causal_mask=causal;dut.seq_len=n;dut.start=1;tick(dut);dut.start=0;
        if(n==0){if(!dut.done||dut.busy)return 1;tick(dut);continue;}
        std::vector<uint8_t>x;
        for(unsigned i=0;i<n;++i){
            x.push_back(uint8_t(i%3==0?-128:(i%3==1?127:16)));
            if(i%5==0){dut.data_valid=0;tick(dut);}
            dut.data_valid=1;dut.data_in=x.back();tick(dut);
        }
        dut.data_valid=0;auto expected=softmax_reference(x,row,causal);
        unsigned count=0;bool done=false;
        for(unsigned c=0;c<200&&!done;++c){tick(dut);
            if(dut.out_valid){if(count>=n||dut.data_out!=expected[count]){std::cerr<<"FAIL softmax at "<<count<<'\n';return 1;}++count;}
            done=dut.done;
        }
        if(!done||count!=n||dut.busy)return 1;
        tick(dut);
    }
    std::cout<<"PASS: signed Q4 softmax, masked/unmasked, zero/full length, bubbles and repeat\n";dut.final();
}
