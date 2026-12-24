// Numerical GEMM -> GELU -> DMA store, plus all codes and length boundaries.
#include <cstdint>
#include <iostream>
#include <vector>
#include <verilated.h>
#include "Vnpu_gelu.h"
#include "Vnpu_gelu___024root.h"
#include "common/npu_program_test.h"
#include "common/axi_memory.h"
#include "common/gelu_reference.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    constexpr uint8_t guard = 0xA5;
    constexpr uint16_t a=0x100, b=0x200, c=0x300, d=0x400;
    constexpr uint16_t src=0x1000, dst=0x3000, count=4096;
    constexpr uint32_t external=0x12340007;
    AxiMemory bus;
    std::vector<std::pair<uint16_t,uint8_t>> initial, expected;
    auto keep = [&](uint16_t addr, uint8_t value) {
        initial.emplace_back(addr,value); expected.emplace_back(addr,value);
    };
    keep(a,1);
    const std::vector<int> vals={-128,-32,-16,-8,0,8,16,127};
    for (unsigned i=0;i<vals.size();++i) {
        keep(b+i,uint8_t(vals[i]));
        initial.emplace_back(c+i,guard);
        expected.emplace_back(c+i,uint8_t(vals[i]));
        initial.emplace_back(d+i,guard);
        expected.emplace_back(d+i,gelu_reference(uint8_t(vals[i])));
        bus.mem[external+i]=guard;
    }
    for (uint16_t base:{c,d,src,dst}) keep(base-1,guard);
    keep(c+vals.size(),guard); keep(d+vals.size(),guard);
    keep(src+count,guard); keep(dst+count,guard);
    keep(0x6000,guard); keep(0x6001,guard);
    for(unsigned i=0;i<count;++i) {
        keep(src+i,uint8_t(i));
        initial.emplace_back(dst+i,guard);
        expected.emplace_back(dst+i,gelu_reference(uint8_t(i)));
    }
    // In-place, one element; zero length must not modify guard.
    initial.emplace_back(0x7000,uint8_t(-16));
    expected.emplace_back(0x7000,gelu_reference(uint8_t(-16)));
    const std::vector<Instruction> program={
        {OP_GEMM,2,c,a,b,1,uint16_t(vals.size()),1,0x0100},
        {OP_GELU,0,d,c,0,0,uint16_t(vals.size())},
        {OP_DMA_STORE,0,uint16_t(external),d,0,uint16_t(vals.size()),0,0,uint16_t(external>>16)},
        {OP_GELU,0,dst,src,0,0,count},
        {OP_GELU,0,0x7000,0x7000,0,0,1},
        {OP_GELU,0,0x6000,src,0,0,0},
        {OP_END}};
    return run_npu_program_test<Vnpu_gelu>("gelu",program,initial,[&](Vnpu_gelu& top) {
        const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
        unsigned errors=0;
        for(const auto& [addr,value]:expected) if(sram[addr]!=value) {
            if(++errors<=8) std::cerr<<"FAIL: SRAM["<<std::hex<<addr<<"] expected "
                <<unsigned(value)<<" got "<<unsigned(sram[addr])<<'\n';
        }
        bool ok=!errors && !bus.failed && bus.writes.size()==vals.size();
        for(unsigned i=0;i<vals.size();++i)
            ok &= bus.mem[external+i]==gelu_reference(uint8_t(vals[i]));
        if(!ok) std::cerr<<"FAIL: GELU numerical or DMA mismatch ("<<std::dec<<errors<<" SRAM bytes)\n";
        else std::cout<<"PASS: GEMM -> GELU -> DMA, all 256 codes, 4096/1/0 lengths, in-place and guards\n";
        return ok;
    },100000,[&](Vnpu_gelu& top,unsigned cycle){bus.step(top,cycle);});
}
