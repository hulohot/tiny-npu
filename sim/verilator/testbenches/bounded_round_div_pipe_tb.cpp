#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <stdexcept>
#include <verilated.h>
#include "Vbounded_round_div_pipe.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vbounded_round_div_pipe top;
    auto tick=[&](){top.clk=0;top.eval();top.clk=1;top.eval();};
    top.rst_n=0;top.in_valid=0;tick();top.rst_n=1;
    struct Expected { unsigned magnitude, tag, cycle; };
    std::deque<Expected> pending;
    unsigned sent=0,received=0,cycle=0;
    auto drive=[&](bool valid,uint64_t n,uint32_t d,unsigned tag) {
        if(valid) {
            uint64_t q=0;
            if(d){q=n/d;auto r=n%d;if(2*r>d||(2*r==d&&(q&1)))++q;}
            pending.push_back({q>128?128:unsigned(q),tag,cycle+9});
            ++sent;
        }
        top.in_valid=valid;top.magnitude=n;top.denominator=d;top.in_tag=tag;
        tick();++cycle;
        bool expected_valid=!pending.empty() && pending.front().cycle==cycle;
        if(bool(top.out_valid)!=expected_valid)throw std::runtime_error("pipeline valid latency mismatch");
        if(top.out_valid) {
            if(top.rounded!=pending.front().magnitude ||
               top.out_tag!=pending.front().tag)throw std::runtime_error("pipeline mismatch");
            pending.pop_front();++received;
        }
    };
    std::mt19937_64 rng(0x50495045);
    for(uint32_t d=1;d<=257;++d) for(unsigned q=0;q<=130;++q) {
        for(uint32_t r:{0u,d/2,(d-1)/2,d-1}) {
            if((rng()&7)==0)drive(false,0,0,0);
            drive(true,uint64_t(d)*q+r,d,unsigned(rng()&3));
        }
    }
    for(unsigned i=0;i<10000;++i)drive(true,rng()&((uint64_t(1)<<42)-1),uint32_t(rng()),unsigned(rng()&3));
    drive(true,0,0,0);drive(true,1,0,1);drive(true,(uint64_t(1)<<42)-1,1,2);
    for(int i=0;i<12;++i)drive(false,0,0,0);
    if(!pending.empty()||sent!=received)throw std::runtime_error("lost output");
    // In-flight reset invalidates every pending tag.
    drive(true,1,2,1);drive(true,3,2,2);
    top.rst_n=0;top.in_valid=0;tick();pending.clear();top.rst_n=1;
    for(int i=0;i<12;++i){tick();if(top.out_valid)throw std::runtime_error("stale output after reset");}
    std::cout<<"PASS: "<<received<<" pipelined exact ratio values and aligned tags\n";
}
