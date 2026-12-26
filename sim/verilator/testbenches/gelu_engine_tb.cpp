#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vgelu_engine.h"
#include "common/gelu_reference.h"

static void tick(Vgelu_engine& dut) {
    dut.clk=0; dut.eval();
    dut.clk=1; dut.eval();
}
int main(int argc, char** argv) {
    Verilated::commandArgs(argc,argv);
    Vgelu_engine dut;
    dut.rst_n=0; dut.start=0; dut.data_valid=0; dut.num_elements=0; dut.high_precision=0; dut.silu_mode=0;
    tick(dut); dut.rst_n=1; tick(dut);
    for(bool silu:{false,true,false}) for(bool high:{false,true,false}) for(unsigned count:{0u,1u,256u,4096u}) {
        dut.high_precision=high; dut.silu_mode=silu;
        dut.num_elements=count; dut.start=1; tick(dut); dut.start=0;
        if(bool(dut.busy)!=(count!=0) || bool(dut.done)!=(count==0)) return 1;
        unsigned outputs=0;
        for(unsigned i=0;i<count;++i) {
            if(i%7==0) {
                dut.data_valid=0; tick(dut);
                if(dut.out_valid || dut.done || !dut.busy) return 1;
            }
            dut.data_valid=1; dut.data_in=uint8_t(i+240); tick(dut);
            if(!dut.out_valid || dut.data_out!=(silu?silu_reference(uint8_t(i+240),high?10:4):gelu_reference(uint8_t(i+240),high?10:4)) ||
               bool(dut.done)!=(i+1==count) || bool(dut.busy)!=(i+1!=count)) {
                std::cerr<<"FAIL: GELU code "<<unsigned(dut.data_in)<<" count "<<count<<'\n';
                return 1;
            }
            ++outputs;
        }
        dut.data_valid=0; tick(dut);
        if(outputs!=count || dut.out_valid || dut.busy || dut.done) return 1;
    }
    std::cout<<"PASS: GELU/SiLU all codes, bubbles, repeated launches, 0/1/256/4096 counts\n";
    dut.final();
}
