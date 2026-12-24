// Real top-level AXI-Lite transactions, including independent channels and
// backpressure on both responses. DMA errors exercise sticky STATUS.
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <verilated.h>
#include "Vnpu_axil.h"
#include "common/npu_utils.h"
#include "common/axi_memory.h"

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    namespace fs=std::filesystem;
    fs::create_directories("axil_mem");
    fs::current_path("axil_mem");
    std::vector<uint8_t> image(65536,0);
    Instruction{OP_DMA_LOAD,0,0x100,0x200,0,1}.pack(image.data()+0x1000);
    Instruction{OP_END}.pack(image.data()+0x1010);
    Instruction{OP_END}.pack(image.data()+0x1200); // 16 NOPs then END
    Instruction{OP_DMA_LOAD,0,0x300,0x400,0,24}.pack(image.data()+0x1300);
    Instruction{OP_END}.pack(image.data()+0x1310);
    Instruction{OP_DMA_STORE,0,0x500,0x300,0,24}.pack(image.data()+0x1400);
    Instruction{OP_END}.pack(image.data()+0x1410);
    {
        std::ofstream a("sram0_init.hex"),b("sram1_init.hex");
        for(auto v:image) a<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(v)<<'\n';
        for(unsigned i=0;i<8192;++i) b<<"00\n";
    }
    Vnpu_axil t;
    AxiMemory mem;
    mem.mem[0x200]=42;
    for(unsigned i=0;i<24;++i) mem.mem[0x400+i]=uint8_t(i+1);
    unsigned cycles=0, completions=0;
    auto eval=[&]{t.clk=0;t.eval();};
    auto tick=[&]{
        eval();mem.step(t,cycles++);
        t.clk=1;t.eval();
        if(t.done)++completions;
    };
    t.rst_n=0; t.s_axi_awvalid=t.s_axi_wvalid=t.s_axi_arvalid=0;
    t.s_axi_bready=t.s_axi_rready=0;
    for(int i=0;i<4;++i)tick();
    t.rst_n=1;tick();
    require(!t.s_axi_bvalid&&!t.s_axi_rvalid,"spurious reset response");

    auto aw=[&](uint32_t addr){
        t.s_axi_awaddr=addr;t.s_axi_awvalid=1;eval();
        require(t.s_axi_awready,"AW not accepted");
        tick();t.s_axi_awvalid=0;t.s_axi_awaddr=0x38;
    };
    auto w=[&](uint32_t value,unsigned strobe){
        t.s_axi_wdata=value;t.s_axi_wstrb=strobe;t.s_axi_wvalid=1;eval();
        require(t.s_axi_wready,"W not accepted");
        tick();t.s_axi_wvalid=0;t.s_axi_wdata=0xDEADBEEF;t.s_axi_wstrb=0;
    };
    auto response=[&](unsigned expected,unsigned stall){
        for(unsigned i=0;!t.s_axi_bvalid&&i<10;++i)tick();
        require(t.s_axi_bvalid&&t.s_axi_bresp==expected,"incorrect B response");
        for(unsigned i=0;i<stall;++i){
            eval();
            require(t.s_axi_bvalid&&t.s_axi_bresp==expected&&
                    !t.s_axi_awready&&!t.s_axi_wready,"B stall violated");
            tick();
        }
        t.s_axi_bready=1;tick();t.s_axi_bready=0;
        require(!t.s_axi_bvalid,"duplicate B response");
    };
    auto write=[&](uint32_t addr,uint32_t value,unsigned strobe=15,unsigned resp=0){
        aw(addr);w(value,strobe);response(resp,2);
    };
    auto ar=[&](uint32_t addr){
        t.s_axi_araddr=addr;t.s_axi_arvalid=1;eval();
        require(t.s_axi_arready,"AR not accepted");
        tick();t.s_axi_arvalid=0;t.s_axi_araddr=0x38;
        require(t.s_axi_rvalid&&!t.s_axi_rresp,"incorrect R response");
    };
    auto read=[&](uint32_t addr){
        ar(addr);uint32_t v=t.s_axi_rdata;
        t.s_axi_rready=1;tick();t.s_axi_rready=0;
        require(!t.s_axi_rvalid,"duplicate R response");
        return v;
    };

    aw(8);for(int i=0;i<4;++i){eval();require(!t.s_axi_awready&&t.s_axi_wready&&!t.s_axi_bvalid,"AW-only state");tick();}
    w(0x11223344,15);response(0,6);
    w(0xAABBCCDD,5);for(int i=0;i<4;++i){eval();require(t.s_axi_awready&&!t.s_axi_wready&&!t.s_axi_bvalid,"W-only state");tick();}
    aw(8);response(0,6);
    require(read(8)==0x11BB33DD,"WSTRB byte preservation");
    write(8,0xFFFFFFFF,0);require(read(8)==0x11BB33DD,"zero strobe changed register");
    ar(8);
    write(8,0x1100);
    for(int i=0;i<5;++i){
        eval();require(t.s_axi_rvalid&&!t.s_axi_arready&&t.s_axi_rresp==0&&t.s_axi_rdata==0x11BB33DD,"R snapshot changed");
        tick();
    }
    t.s_axi_rready=1;tick();t.s_axi_rready=0;
    require(read(8)==0x1100,"new read not updated");
    write(12,17);
    write(0,1,2);require(!t.busy,"non-start strobe launched program");
    write(0,1,1);require(t.busy,"CTRL launch did not start");
    ar(4); require(t.s_axi_rdata==1,"busy STATUS");
    write(8,0x9999,15,2);write(0,1,1,2);
    write(0,0,1); // clear CTRL while busy: re-arm, not a second launch
    write(0,1,1,2); // rejected even after re-arm; no deferred launch
    for(unsigned i=0;t.busy&&i<2000;++i) {
        eval();require(t.s_axi_rvalid&&!t.s_axi_arready&&t.s_axi_rdata==1&&!t.s_axi_rresp,"volatile STATUS changed under R stall");
        tick();
    }
    require(!t.busy&&completions==1,"first launch completion");
    require(t.s_axi_rdata==1,"held STATUS changed after completion");
    t.s_axi_rready=1;tick();t.s_axi_rready=0;
    require(read(8)==0x1100&&read(4)==0,"busy config overwrite or stale STATUS");

    write(8,0x1000);write(12,2);
    mem.read_error=true;
    write(0,1,1);
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==2&&mem.reads.size()==1&&(read(4)&4),"DMA fault status");
    write(0,0,1);mem.read_error=false;
    write(0,1,1);
    require((read(4)&4)==0,"fault did not clear on launch");
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==3&&mem.reads.size()==2&&read(4)==0&&!mem.failed,"relaunch failed");
    // Repeat the fault/relaunch sequence with a middle beat error in
    // a multi-beat transaction. DONE must not precede the drained RLAST.
    write(0,0,1);write(8,0x1300);write(12,2);
    mem.read_error_addr=0x408;
    write(0,1,1);
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==4&&mem.reads.size()==26&&!mem.read_addr&&(read(4)&4),"burst fault not drained");
    write(0,0,1);mem.read_error_addr.reset();
    write(0,1,1);
    require((read(4)&4)==0,"burst fault did not clear");
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==5&&mem.reads.size()==50&&!mem.read_addr&&read(4)==0&&!mem.failed,"burst relaunch failed");
    // A write response error is reported only after all beats have
    // transferred. A fresh launch must clear the sticky fault.
    write(0,0,1);write(8,0x1400);write(12,2);
    mem.write_error_addr=0x508;write(0,1,1);
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==6&&mem.writes.size()==24&&!mem.write_addr&&!mem.b_pending&&(read(4)&4),"write burst fault");
    write(0,0,1);mem.write_error_addr.reset();write(0,1,1);
    require((read(4)&4)==0,"write burst fault did not clear");
    for(unsigned i=0;t.busy&&i<2000;++i)tick();
    require(!t.busy&&completions==7&&mem.writes.size()==48&&mem.write_responses==2&&
            !mem.write_addr&&!mem.b_pending&&read(4)==0&&!mem.failed,"write burst relaunch failed");
    for(unsigned i=0;i<24;++i) require(mem.mem[0x500+i]==uint8_t(i+1),"write burst data mismatch");
    t.final();
    std::cout<<"PASS: AXI-Lite AW/W ordering, response stalls, byte strobes, busy protection and fault/relaunch\n";
    return 0;
}
