// Controller regression: request/response with delayed instruction fetch,
// exact address stride, engine-idle gating, END, program length and fault drain.
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <verilated.h>
#include "Vmicrocode_controller.h"
#include "common/npu_utils.h"
static void check(bool condition,const char*message){if(!condition)throw std::runtime_error(message);}
static void run_program(const std::vector<Instruction>& program,unsigned length,unsigned expected_fetches,bool fault_during_fetch=false){
    constexpr uint16_t base=0xF600;
    Vmicrocode_controller top;
    top.clk=0;top.rst_n=0;top.start=0;top.fault=0;top.sram_rd_valid=0;
    top.gemm_busy=top.softmax_busy=top.layernorm_busy=top.gelu_busy=top.vec_busy=top.dma_busy=0;
    top.all_engines_idle=1;top.ucode_base_addr=base;top.ucode_length=length;
    auto tick=[&](){top.clk=0;top.eval();top.clk=1;top.eval();};
    for(int i=0;i<4;++i)tick();
    top.rst_n=1;top.start=1;tick();top.start=0;
    // Alter live base after launch; request must use latched base.
    top.ucode_base_addr=0x1000;
    unsigned fetches=0,delay=0,busy_left=0,dispatches=0;bool pending=false,done=false;
    for(unsigned cycle=0;cycle<500;++cycle){
        top.clk=0;top.eval();
        if(top.vec_start){
            ++dispatches;check(top.vec_src_a==0x1234&&top.vec_dst==0x2345&&top.vec_count==7,"decoded command fields mismatch");
            busy_left=9;
        }
        top.vec_busy=busy_left!=0 && busy_left!=9;top.all_engines_idle=!top.vec_busy;
        top.sram_rd_valid=0;
        if(top.sram_rd_en){
            check(!pending,"duplicate outstanding fetch");
            check(!busy_left,"issued fetch before compute finished");
            check(fetches<expected_fetches && fetches<program.size(),"extra fetch");
            check(top.sram_rd_addr==base+16*fetches,"wrong instruction byte address");
            uint8_t data[16];program[fetches++].pack(data);
            for(unsigned w=0;w<4;++w){
                uint32_t val=0;
                for(unsigned b=0;b<4;++b)val|=uint32_t(data[4*w+b])<<(8*b);
                top.sram_rd_data[w]=val;
            }
            delay=5+fetches%3;pending=true;
            if(fault_during_fetch)top.fault=1;
        }else if(pending){
            if(--delay==0){top.sram_rd_valid=1;pending=false;}
        }
        top.eval();top.clk=1;top.eval();
        if(busy_left)--busy_left;
        if(top.done){check(!pending,"done before fetch drained");done=true;break;}
    }
    check(done,"controller timeout");
    check(fetches==expected_fetches,"wrong fetch count");
    if(!program.empty()&&program[0].opcode==OP_VEC_COPY)check(dispatches==1,"expected exactly one vector dispatch");
    top.final();
}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    try{
        run_program({{OP_NOP},{OP_NOP},{OP_END},{OP_NOP}},4,3);
        run_program({{OP_NOP},{OP_NOP}},2,2);
        run_program({},0,0);
        run_program({{OP_VEC_COPY,0,0x2345,0x1234,0,0,7},{OP_END}},2,2);
        run_program({{OP_NOP},{OP_END}},2,1,true);
        std::cout<<"PASS: delayed aligned fetches, engine-idle gating, END, length and fault drain\n";
    }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
