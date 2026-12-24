#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <verilated.h>
#include "Vbounded_round_div.h"

int main(int argc,char**argv) {
    Verilated::commandArgs(argc,argv);
    Vbounded_round_div top;
    uint64_t checks=0;
    auto check=[&](uint64_t numerator,uint32_t den) {
        unsigned expected=0;
        if(den){
            auto q=numerator/den,r=numerator%den;
            if(2*r>den||(2*r==den&&(q&1)))++q;
            expected=q>128?128:unsigned(q);
        }
        top.magnitude=numerator;top.denominator=den;top.eval();
        if(top.rounded!=expected)throw
            std::runtime_error("bounded rounded quotient mismatch");
        ++checks;
    };
    for(uint32_t den=1;den<=257;++den) for(unsigned q=0;q<=130;++q) {
        uint64_t n=uint64_t(den)*q;
        for(uint32_t r:{0u,den/2,(den-1)/2,den-1})
            check(n+r,den);
        if(n)check(n-1,den);
        check(n+den,den);
    }
    for(uint32_t den:{0x7fffffffU,0x80000000U,0xffffffffU})
        for(unsigned q=0;q<=130;++q){
            check(uint64_t(den)*q+den/2,den);
            check(uint64_t(den)*q+den-1,den);
        }
    std::mt19937_64 rng(0x524154494f);
    for(unsigned i=0;i<10000;++i)
        check(rng()&((uint64_t(1)<<42)-1),uint32_t(rng()));
    check((uint64_t(1)<<42)-1,1);check(0,0);check(1,0);
    top.final();
    std::cout<<"PASS: "<<checks<<" exact bounded ratio values, ties-to-even, saturation and zero denominator\n";
}
