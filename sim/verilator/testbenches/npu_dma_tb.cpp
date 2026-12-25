// Top-level microcode-controlled DMA tests against a byte-addressed AXI slave.
// No host writes to SRAM after initialization: only DUT DMA/ALU may modify it.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <verilated.h>
#include "Vnpu_dma.h"
#include "Vnpu_dma___024root.h"
#include "common/npu_program_test.h"

#include "common/axi_memory.h"

static uint32_t status(Vnpu_dma& top) {
    // Called after completion, when the DMA channels are quiescent.
    top.s_axi_araddr = 4;
    top.s_axi_arvalid = 1;
    top.s_axi_rready = 0;
    top.clk = 0; top.eval();
    if (!top.s_axi_arready) throw std::runtime_error("STATUS AR not ready");
    top.clk = 1; top.eval();
    top.s_axi_arvalid = 0;
    if (!top.s_axi_rvalid || top.s_axi_rresp)
        throw std::runtime_error("STATUS read failed");
    const auto result = top.s_axi_rdata;
    top.s_axi_rready = 1;
    top.clk = 0; top.eval();
    top.clk = 1; top.eval();
    return result;
}

// Independently verify numeric results and actual simultaneous engine
// activity. Every accepted DMA write is considered, including a held
// second masked word when GEMM is writing C.
static int overlap_cases() {
    constexpr unsigned M=5,K=32,N=37;
    constexpr uint16_t a=0x103,b=0x400,c=0x1000,copy=0x3000;
    constexpr uint32_t ext=0x12370000;
    constexpr uint8_t sentinel=0xa5;
    auto data=[](unsigned i,unsigned seed){return uint8_t(i*31+seed*17);};
    for(unsigned mode=0;mode<7;++mode) {
        // 0: disjoint; 1: ordinary LOAD; 2/3/4: overlaps A/B/C;
        // 5: shares the final A word but not its bytes; 6: response error.
        const bool fault=mode==6, expected_overlap=mode==0||fault;
        const uint16_t dst=mode==2?a:mode==3?b:mode==4?c:mode==5?a+M*K:0x2003;
        const unsigned bytes=(mode==0||mode==1||fault)?2048:64;
        AxiMemory bus;
        if(fault)bus.read_error_addr=ext+8;
        std::map<uint16_t,uint8_t> init,golden;
        for(unsigned i=0;i<bytes;++i)init[dst+i]=sentinel;
        init[dst-1]=init[dst+bytes]=init[copy]=sentinel;
        for(unsigned i=0;i<M*K;++i)init[a+i]=data(i,1);
        for(unsigned i=0;i<N*K;++i)init[b+i]=data(i,2);
        for(unsigned i=0;i<M*N*4;++i)init[c+i]=sentinel;
        golden=init;
        for(unsigned i=0;i<M;++i)for(unsigned j=0;j<N;++j) {
            int32_t sum=0;
            for(unsigned k=0;k<K;++k)
                sum+=int8_t(init[a+i*K+k])*int8_t(init[b+j*K+k]);
            for(unsigned lane=0;lane<4;++lane)
                golden[c+4*(i*N+j)+lane]=uint8_t(uint32_t(sum)>>(8*lane));
        }
        unsigned committed=fault?8:bytes;
        for(unsigned i=0;i<bytes;++i) {
            bus.mem[ext+i]=data(i,3);
            if(i<committed)golden[dst+i]=data(i,3);
        }
        if(!fault)golden[copy]=data(0,3);
        std::vector<std::pair<uint16_t,uint8_t>> initial(init.begin(),init.end());
        unsigned overlap=0,held=0,fetch_overlap=0;
        uint16_t held_addr=0;uint8_t held_strb=0;bool pending=false,stable=true;
        std::vector<Instruction> ops={
            {OP_GEMM,0x41,c,a,b,M,N,K},
            {OP_DMA_LOAD,uint8_t(mode==1?0:1),dst,uint16_t(ext),0,uint16_t(bytes),0,0,uint16_t(ext>>16)},
            {OP_VEC_COPY,0,copy,dst,0,0,1},{OP_END}
        };
        // At completion all bytes including the original matrix must be
        // correct, and the dependent COPY must not run after a fault.
        int rc=run_npu_program_test<Vnpu_dma>(("overlap_"+std::to_string(mode)).c_str(),ops,initial,
            [&](Vnpu_dma&top){
                const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                bool ok=!bus.failed && bool(status(top)&4)==fault && bool(overlap)==expected_overlap &&
                        fetch_overlap>0 && stable && !pending &&
                        // A fault drains the complete outstanding burst; here the
                        // revised 256-beat READ covers all 2048 command bytes.
                        bus.reads.size()==bytes;
                if(mode==0)ok &= held>0;
                for(unsigned i=0;i<bus.reads.size();++i)ok &= bus.reads[i]==ext+i;
                for(auto [addr,value]:golden)if(mem[addr]!=value){ok=false;break;}
                if(!ok)std::cerr<<"FAIL: overlap mode "<<mode<<" busy cycles "<<overlap<<" held "<<held<<" fetch "<<fetch_overlap<<'\n';
                return ok;
            },30000,[&](Vnpu_dma&top,unsigned cycle){
                bus.step(top,cycle);
                auto& r=*top.rootp;
                bool g=r.npu_top__DOT__gemm__DOT__state!=0;
                bool d=r.npu_top__DOT__dma__DOT__state!=0;
                overlap+=g&&d;
                fetch_overlap+=g&&r.npu_top__DOT__sram__DOT__uc_state!=0;
                if(pending)stable &= r.npu_top__DOT__dma_wr_request &&
                    r.npu_top__DOT__dma_wr_addr==held_addr &&
                    r.npu_top__DOT__dma_wr_strb==held_strb;
                pending=r.npu_top__DOT__dma_wr_request&&!r.npu_top__DOT__dma_wr_en;
                if(pending){++held;held_addr=r.npu_top__DOT__dma_wr_addr;held_strb=r.npu_top__DOT__dma_wr_strb;}
            });
        if(rc)return rc;
    }
    std::cout<<"PASS: disjoint GEMM/LOAD overlap, held writes, serial RAW/WAR/WAW/word hazards, fault drain and dependent COPY\n";
    // A flagged GEMM targeting future microcode must not fetch it early.
    // Its zero INT32 result leaves the next NOP encoding unchanged.
    unsigned early=0;
    int rc=run_npu_program_test<Vnpu_dma>("overlap_code_gemm",
        {{OP_GEMM,0x41,0xf610,a,b,1,1,1},{OP_NOP},{OP_END}},
        {{a,0},{b,1}},[&](Vnpu_dma&top){return !early && !(status(top)&4);},
        2000,{}, {},0xf600,[&](Vnpu_dma&top){
            const auto&r=*top.rootp;
            early+=(r.npu_top__DOT__gemm__DOT__state!=0)&&r.npu_top__DOT__sram__DOT__uc_state!=0;
        });
    if(rc)return rc;
    // A prefetch that changes future microcode must also remain serial.
    AxiMemory code;
    uint8_t raw[16];Instruction{OP_VEC_COPY,0,copy,a,0,0,1}.pack(raw);
    for(unsigned i=0;i<16;++i)code.mem[ext+i]=raw[i];
    unsigned concurrent=0;
    rc=run_npu_program_test<Vnpu_dma>("overlap_code_dma",
        {{OP_GEMM,0x41,c,a,b,1,1,1},{OP_DMA_LOAD,1,0xf620,uint16_t(ext),0,16,0,0,uint16_t(ext>>16)},{OP_NOP},{OP_END}},
        {{a,42},{b,1},{copy,sentinel}},[&](Vnpu_dma&top){
            const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            return !concurrent&&!code.failed&&mem[copy]==42&&!(status(top)&4);
        },2000,[&](Vnpu_dma&top,unsigned cycle){
            code.step(top,cycle);const auto&r=*top.rootp;
            concurrent+=(r.npu_top__DOT__gemm__DOT__state!=0)&&(r.npu_top__DOT__dma__DOT__state!=0);
        });
    if(rc)return rc;
    std::cout<<"PASS: code-writing GEMM and LOAD retain serialized self-modifying instruction semantics\n";
    // END or length exhaustion may follow an opted-in GEMM directly;
    // neither may complete before the outstanding result has committed.
    for(bool explicit_end:{false,true}) {
        std::vector<Instruction> ops={{OP_GEMM,0x41,c,a,b,1,1,1}};
        if(explicit_end)ops.push_back({OP_END});
        rc=run_npu_program_test<Vnpu_dma>(explicit_end?"overlap_end":"overlap_length",
            ops,{{a,42},{b,2},{c,sentinel}},[&](Vnpu_dma&top){
                const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                return mem[c]==84&&mem[c+1]==0&&mem[c+2]==0&&mem[c+3]==0&&!(status(top)&4);
            },2000);
        if(rc)return rc;
    }
    std::cout<<"PASS: flagged GEMM drains before END or length exhaustion\n";
    return 0;
}

// A full-speed slave delivers one beat per edge. Verify exact acceptance
// and commit timing, including 4KiB burst boundary, odd tail, word split
// and the dependent COPY after the final buffered beat.
static int streaming_load_cases() {
    constexpr uint32_t ext=0x1234ff80;
    constexpr unsigned bytes=273;
    constexpr uint16_t copy=0x5000;
    for(unsigned offset:{0u,3u}) {
        const uint16_t dst=0x3500+offset;
        AxiMemory bus;bus.stream_reads=true;
        std::vector<std::pair<uint16_t,uint8_t>> init={{copy,0xa5},{uint16_t(dst-1),0xa5},{uint16_t(dst+bytes),0xa5}};
        for(unsigned i=0;i<bytes;++i){
            bus.mem[ext+i]=uint8_t(i*37+11);
            init.emplace_back(dst+i,0xa5);
        }
        std::vector<unsigned> accepted,committed;
        int rc=run_npu_program_test<Vnpu_dma>(("stream_"+std::to_string(offset)).c_str(),
            {{OP_DMA_LOAD,0,dst,uint16_t(ext),0,bytes,0,0,uint16_t(ext>>16)},
             {OP_VEC_COPY,0,copy,uint16_t(dst+bytes-1),0,0,1},{OP_END}},init,
            [&](Vnpu_dma&top){
                const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                bool ok=!bus.failed && !(status(top)&4) && bus.reads.size()==bytes &&
                        mem[dst-1]==0xa5&&mem[dst+bytes]==0xa5&&mem[copy]==bus.mem[ext+bytes-1] &&
                        accepted.size()==bus.read_beats.size() &&
                        bool(bus.read_backpressure)==bool(offset);
                // Every accepted beat commits exactly one edge later,
                // plus a second edge for an independently unaligned word.
                size_t beat=0,word=0;
                for(auto [addr,count,size]:bus.read_transactions){
                    (void)addr;
                    for(unsigned i=0;i<count && beat<accepted.size();++i,++beat){
                        unsigned words=(size==8&&offset)?2:1;
                        if(i)ok &= accepted[beat]==accepted[beat-1]+words;
                        for(unsigned j=0;j<words;++j,++word)
                            ok &= word<committed.size()&&committed[word]==accepted[beat]+1+j;
                    }
                }
                ok &= beat==accepted.size()&&word==committed.size();
                for(unsigned i=0;i<bytes;++i)ok &= i<bus.reads.size()&&mem[dst+i]==bus.mem[ext+i]&&bus.reads[i]==ext+i;
                if(!ok)std::cerr<<"FAIL: continuous R stream offset "<<offset<<" accepted "<<accepted.size()<<" committed "<<committed.size()<<'\n';
                return ok;
            },4000,[&](Vnpu_dma&top,unsigned cycle){
                bus.step(top,cycle);
                if(top.m_axi_rvalid&&top.m_axi_rready)accepted.push_back(cycle);
                if(top.rootp->npu_top__DOT__dma_wr_en)committed.push_back(cycle);
            });
        if(rc)return rc;
    }
    std::cout<<"PASS: one R beat per cycle aligned, two masked commits unaligned, continuous receive/commit, final flush before dependent COPY\n";
    // An invalid beat can be accepted on the precise edge the older
    // beat commits. Both intermediate error/drain and errored RLAST
    // must preserve committed bytes without buffering the bad beat.
    for(unsigned offset:{0u,3u})for(unsigned bad:{8u,120u}){
        const uint16_t dst=0x3500+offset;
        AxiMemory bus;bus.stream_reads=true;bus.read_error_addr=ext+bad;
        std::vector<std::pair<uint16_t,uint8_t>> init={{copy,0xa5},{uint16_t(dst-1),0xa5},{uint16_t(dst+128),0xa5}};
        for(unsigned i=0;i<128;++i){
            bus.mem[ext+i]=uint8_t(i*17+3);init.emplace_back(dst+i,0xa5);
        }
        const int rc=run_npu_program_test<Vnpu_dma>(("stream_fault_"+std::to_string(offset)+"_"+std::to_string(bad)).c_str(),
            {{OP_DMA_LOAD,0,dst,uint16_t(ext),0,128,0,0,uint16_t(ext>>16)},
             {OP_VEC_COPY,0,copy,dst,0,0,1},{OP_END}},init,
            [&](Vnpu_dma&top){
                const SramByteView mem{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                bool ok=!bus.failed&&(status(top)&4)&&bus.reads.size()==128&&
                        mem[copy]==0xa5&&mem[dst-1]==0xa5&&mem[dst+128]==0xa5;
                for(unsigned i=0;i<128;++i)ok &= mem[dst+i]==(i<bad?bus.mem[ext+i]:0xa5);
                return ok;
            },3000,[&](Vnpu_dma&top,unsigned cycle){bus.step(top,cycle);});
        if(rc)return rc;
    }
    std::cout<<"PASS: streaming response error and invalid RLAST beat preserve earlier aligned/split commits\n";
    return 0;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    constexpr uint16_t in = 0x100, out = 0x200, guard = 0x300;
    constexpr uint32_t external_in = 0x1234FFFD, external_out = 0xABCD001F;
    // 11 bytes cross lane, aligned-word and 64KiB address boundaries.
    constexpr uint16_t n = 11;
    constexpr uint8_t sentinel = 0xA5;
    AxiMemory mem;
    std::vector<std::pair<uint16_t, uint8_t>> initial = {
        {in - 1, sentinel}, {in + n, sentinel}, {out - 1, sentinel},
        {out + n, sentinel}, {guard, sentinel}
    };
    std::vector<uint8_t> expected;
    for (unsigned i = 0; i < n; ++i) {
        uint8_t value = static_cast<uint8_t>(i * 37 + 5);
        expected.push_back(value);
        initial.emplace_back(in + i, sentinel);
        initial.emplace_back(out + i, sentinel);
        mem.mem[external_in + i] = value;
        mem.mem[external_out + i] = sentinel;
    }
    mem.mem[external_out - 1] = sentinel;
    mem.mem[external_out + n] = sentinel;
    auto load = [&](uint32_t addr, uint16_t dest, uint16_t count) {
        return Instruction{OP_DMA_LOAD, 0, dest, uint16_t(addr), 0, count, 0, 0, uint16_t(addr >> 16)};
    };
    auto store = [&](uint16_t src, uint32_t addr, uint16_t count) {
        return Instruction{OP_DMA_STORE, 0, uint16_t(addr), src, 0, count, 0, 0, uint16_t(addr >> 16)};
    };
    int result = run_npu_program_test<Vnpu_dma>(
        "dma_normal", {load(external_in, in, n), {OP_VEC_COPY, 0, out, in, 0, 0, n},
                       store(out, external_out, n), load(external_in, guard, 0),
                       store(guard, external_out, 0), {OP_END}}, initial,
        [&](Vnpu_dma& top) {
            const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok = !mem.failed && mem.reads.size() == n && mem.writes.size() == n &&
                      (status(top) & 4) == 0;
            for (unsigned i = 0; i < n; ++i)
                ok &= sram[in + i] == expected[i] && sram[out + i] == expected[i] &&
                      mem.mem[external_out + i] == expected[i] &&
                      i < mem.reads.size() && i < mem.writes.size() &&
                      mem.reads[i] == external_in + i && mem.writes[i] == external_out + i;
            ok &= sram[in - 1] == sentinel && sram[in + n] == sentinel &&
                  sram[out - 1] == sentinel && sram[out + n] == sentinel &&
                  sram[guard] == sentinel && mem.mem[external_out - 1] == sentinel &&
                  mem.mem[external_out + n] == sentinel;
            if (!ok) std::cerr << "FAIL: DMA numerical/transaction mismatch\n";
            else std::cout << "PASS: unaligned DMA load -> vector COPY -> store, zero lengths and guards\n";
            return ok;
        }, 2000, [&](Vnpu_dma& top, unsigned cycle) { mem.step(top, cycle); });
    if (result) return result;

    // Exhaustive head/tail combinations, aligned 64-bit transfers, zero
    // length, 4KiB/64KiB crossings and unaligned SRAM independently of DDR.
    auto beats_for=[](uint32_t addr,unsigned count) {
        std::vector<std::pair<uint32_t,unsigned>> beats;
        while(count) {
            unsigned size=(addr%8==0 && count>=8) ? 8 : 1;
            beats.emplace_back(addr,size); addr+=size; count-=size;
        }
        return beats;
    };
    auto bursts_for=[](uint32_t addr,unsigned count,unsigned max_beats) {
        std::vector<std::tuple<uint32_t,unsigned,unsigned>> bursts;
        while(count) {
            unsigned size=(addr%8==0 && count>=8)?8:1;
            unsigned beats=size==8?std::min({max_beats,count/8,(4096u-(addr&4095u))/8}):1;
            bursts.emplace_back(addr,beats,size);
            addr+=size*beats; count-=size*beats;
        }
        return bursts;
    };
    for(unsigned offset=0;offset<8;++offset) {
        AxiMemory wide;
        wide.stream_reads=true;
        std::vector<Instruction> ops;
        std::vector<std::pair<uint16_t,uint8_t>> init, golden;
        std::vector<uint32_t> reads,writes;
        std::vector<uint16_t> expected_sram_reads,sram_reads;
        std::vector<unsigned> sram_read_cycles;
        std::vector<std::pair<uint16_t,uint8_t>> expected_sram_writes,sram_writes;
        std::vector<std::pair<uint32_t,unsigned>> read_beats,write_beats;
        std::vector<std::tuple<uint32_t,unsigned,unsigned>> read_transactions,write_transactions;
        unsigned ci=0;
        for(unsigned count:{0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,37u,127u,128u,129u,256u,273u}) {
            uint32_t src=0x4321FFF8u+offset+ci*0x10000u;
            uint32_t dst=0x7654FFF8u+(7-offset)+ci*0x10000u;
            uint16_t local=uint16_t(0x1000+ci*320+((offset+ci)%8));
            // Check every neighbouring lane, not just the nearest guard.
            for(unsigned g=1;g<=8;++g) {
                init.emplace_back(local-g,sentinel);
                init.emplace_back(local+count+g-1,sentinel);
                golden.emplace_back(local-g,sentinel);
                golden.emplace_back(local+count+g-1,sentinel);
            }
            wide.mem[src-1]=wide.mem[src+count]=sentinel;
            wide.mem[dst-1]=wide.mem[dst+count]=sentinel;
            for(unsigned i=0;i<count;++i) {
                uint8_t byte=uint8_t(i*31+offset*17+ci*13);
                init.emplace_back(local+i,sentinel);
                golden.emplace_back(local+i,byte);
                wide.mem[src+i]=byte;
                wide.mem[dst+i]=sentinel;
                reads.push_back(src+i); writes.push_back(dst+i);
                expected_sram_reads.push_back(local+i);
            }
            auto rb=beats_for(src,count),wb=beats_for(dst,count);
            unsigned addr=local;
            for(auto [ddr,size]:rb) {
                (void)ddr;
                const unsigned lane=addr&7;
                const unsigned first=std::min(size,8-lane);
                expected_sram_writes.emplace_back(addr&~7u,
                    uint8_t(((1u<<first)-1)<<lane));
                if(size>first)
                    expected_sram_writes.emplace_back((addr&~7u)+8,
                        uint8_t((1u<<(size-first))-1));
                addr+=size;
            }
            auto tx=bursts_for(src,count,256),wt=bursts_for(dst,count,16);
            read_transactions.insert(read_transactions.end(),tx.begin(),tx.end());
            write_transactions.insert(write_transactions.end(),wt.begin(),wt.end());
            read_beats.insert(read_beats.end(),rb.begin(),rb.end());
            write_beats.insert(write_beats.end(),wb.begin(),wb.end());
            ops.push_back(load(src,local,count));
            ops.push_back(store(local,dst,count));
            ++ci;
        }
        ops.push_back({OP_END});
        std::string name="dma_width_"+std::to_string(offset);
        result=run_npu_program_test<Vnpu_dma>(name.c_str(),ops,init,
            [&](Vnpu_dma& top) {
                const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                bool ok=!wide.failed && (status(top)&4)==0 &&
                    wide.reads==reads && wide.writes==writes &&
                    wide.read_beats==read_beats && wide.write_beats==write_beats &&
                    wide.read_transactions==read_transactions && !wide.read_addr && wide.read_backpressure>0 &&
                    wide.write_transactions==write_transactions && !wide.write_addr && !wide.b_pending &&
                    wide.write_responses==write_transactions.size() && wide.write_backpressure>0 &&
                    sram_reads==expected_sram_reads && sram_read_cycles.size()==expected_sram_reads.size() &&
                    sram_writes==expected_sram_writes;
                // A full-width beat must read its eight SRAM bytes on
                // consecutive edges; each byte is requested exactly once.
                size_t sample=0;
                for(auto [addr,size]:write_beats) {
                    (void)addr;
                    for(unsigned j=1;j<size && sample+j<sram_read_cycles.size();++j)
                        ok &= sram_read_cycles[sample+j]==sram_read_cycles[sample]+j;
                    sample+=size;
                }
                for(auto [addr,value]:golden) ok &= sram[addr]==value;
                for(size_t i=0;i<reads.size();++i) ok &= wide.mem[writes[i]]==wide.mem[reads[i]];
                unsigned index=0;
                for(unsigned count:{0u,1u,7u,8u,9u,15u,16u,17u,31u,32u,37u,127u,128u,129u,256u,273u}) {
                    uint32_t dst=0x7654FFF8u+(7-offset)+index*0x10000u;
                    ok &= wide.mem[dst-1]==sentinel && wide.mem[dst+count]==sentinel;
                    ++index;
                }
                if(!ok) std::cerr<<"FAIL: mixed-width DMA offset "<<offset<<'\n';
                return ok;
            },100000,[&](Vnpu_dma& top,unsigned cycle){
                wide.step(top,cycle);
                if(top.rootp->npu_top__DOT__dma_rd_en) {
                    sram_reads.push_back(top.rootp->npu_top__DOT__dma_rd_addr);
                    sram_read_cycles.push_back(cycle);
                }
                if(top.rootp->npu_top__DOT__dma_wr_en)
                    sram_writes.emplace_back(top.rootp->npu_top__DOT__dma_wr_addr,
                                             top.rootp->npu_top__DOT__dma_wr_strb);
            });
        if(result) return result;
    }
    std::cout<<"PASS: all DDR offsets, exact byte heads/tails and bounded aligned read/write bursts, exact masked SRAM word writes, SRAM guards, consecutive SRAM reads and boundary crossings\n";

    // Wide response faults: a failed read beat must write no bytes from
    // that beat; a write B error may already have committed its entire
    // burst. Subsequent transactions and microcode must not execute.
    for(bool writing:{false,true}) {
        constexpr uint32_t addr=0x12350000;
        constexpr unsigned count=152;
        AxiMemory fault;
        fault.stream_reads=true;
        std::vector<std::pair<uint16_t,uint8_t>> init={{in-1,sentinel},{in+count,sentinel},{out,sentinel}};
        for(unsigned i=0;i<count;++i) {
            init.emplace_back(in+i,writing ? uint8_t(i+1) : sentinel);
            fault.mem[addr+i]=writing ? sentinel : uint8_t(i+1);
        }
        if(writing) fault.write_error_addr=addr+8;
        else fault.read_error_addr=addr+8;
        result=run_npu_program_test<Vnpu_dma>(writing?"dma_wide_write_fault":"dma_wide_read_fault",
            {writing?store(in,addr,count):load(addr,in,count),{OP_VEC_COPY,0,out,in,0,0,1},{OP_END}},init,
            [&](Vnpu_dma& top) {
                const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                const std::vector<std::tuple<uint32_t,unsigned,unsigned>> expected_tx={{addr,16,8}};
                bool ok=!fault.failed && (status(top)&4) && sram[out]==sentinel &&
                    sram[in-1]==sentinel && sram[in+count]==sentinel;
                if(writing) {
                    ok &= fault.write_transactions==expected_tx && fault.write_beats.size()==16 &&
                        fault.writes.size()==128 && !fault.write_addr && !fault.b_pending && fault.write_responses==1;
                    for(unsigned i=0;i<count;++i) ok &= fault.mem[addr+i]==(i<128?uint8_t(i+1):sentinel);
                } else {
                    ok &= fault.read_transactions==std::vector<std::tuple<uint32_t,unsigned,unsigned>>{{addr,19,8}} &&
                        fault.read_beats.size()==19 && fault.reads.size()==152 && !fault.read_addr;
                    for(unsigned i=0;i<count;++i) ok &= sram[in+i]==(i<8?uint8_t(i+1):sentinel);
                }
                if(!ok) std::cerr<<"FAIL: wide DMA response fault\n";
                return ok;
            },3000,[&](Vnpu_dma&top,unsigned cycle){fault.step(top,cycle);});
        if(result) return result;
    }
    std::cout<<"PASS: wide response faults drain reads or complete the errored write burst, abort later operations\n";

    // Malformed last markers: early RLAST ends the response, while a
    // missing expected RLAST must discard the invalid beat and drain
    // through the eventual marker. Neither case may commit that beat.
    for(bool early:{false,true}) {
        constexpr uint32_t addr=0x12360000;
        AxiMemory bad;
        bad.stream_reads=true;
        if(early) bad.early_last_addr=addr+8;
        else bad.late_last_addr=addr+16;
        std::vector<std::pair<uint16_t,uint8_t>> init={{in-1,sentinel},{in+24,sentinel},{out,sentinel}};
        for(unsigned i=0;i<32;++i) {
            bad.mem[addr+i]=uint8_t(i+1);
            if(i<24) init.emplace_back(in+i,sentinel);
        }
        result=run_npu_program_test<Vnpu_dma>(early?"dma_early_last":"dma_late_last",
            {load(addr,in,24),{OP_VEC_COPY,0,out,in,0,0,1},{OP_END}},init,
            [&](Vnpu_dma&top) {
                const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                bool ok=!bad.failed && !bad.read_addr && (status(top)&4) && sram[out]==sentinel &&
                    sram[in-1]==sentinel && sram[in+24]==sentinel &&
                    bad.read_transactions==std::vector<std::tuple<uint32_t,unsigned,unsigned>>{{addr,3,8}} &&
                    bad.read_beats.size()==(early?2:4);
                for(unsigned i=0;i<24;++i) ok &= sram[in+i]==(i<(early?8:16)?uint8_t(i+1):sentinel);
                if(!ok) std::cerr<<"FAIL: malformed RLAST handling\n";
                return ok;
            },3000,[&](Vnpu_dma&top,unsigned cycle){bad.step(top,cycle);});
        if(result) return result;
    }
    std::cout<<"PASS: early/late RLAST abort and drain without committing invalid beats\n";

    // A failing read must not write SRAM or execute following instructions.
    AxiMemory read_fault;
    read_fault.read_error = true;
    read_fault.mem[external_in] = 0x42;
    result = run_npu_program_test<Vnpu_dma>(
        "dma_read_error", {load(external_in, in, 1), {OP_VEC_COPY, 0, out, in, 0, 0, 1}, {OP_END}},
        {{in, sentinel}, {out, 0x5A}},
        [&](Vnpu_dma& top) {
            const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok = !read_fault.failed && read_fault.reads.size() == 1 &&
                      (status(top) & 4) && sram[in] == sentinel && sram[out] == 0x5A;
            if (!ok) std::cerr << "FAIL: read fault was not reported/aborted\n";
            else std::cout << "PASS: read response error aborts program without SRAM write\n";
            return ok;
        }, 1000, [&](Vnpu_dma& top, unsigned cycle) { read_fault.step(top, cycle); });
    if (result) return result;

    AxiMemory write_fault;
    write_fault.write_error = true;
    result = run_npu_program_test<Vnpu_dma>(
        "dma_write_error", {store(in, external_out, 2), {OP_VEC_COPY, 0, out, in, 0, 0, 1}, {OP_END}},
        {{in, 0x42}, {in + 1, 0x43}, {out, sentinel}},
        [&](Vnpu_dma& top) {
            const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok = !write_fault.failed && write_fault.writes.size() == 1 &&
                      (status(top) & 4) && sram[out] == sentinel;
            if (!ok) std::cerr << "FAIL: write fault was not reported/aborted\n";
            else std::cout << "PASS: write response error aborts remaining bytes and program\n";
            return ok;
        }, 1000, [&](Vnpu_dma& top, unsigned cycle) { write_fault.step(top, cycle); });
    if (result) return result;

    // DMA may populate a later instruction in the same SRAM. Do not
    // fetch it before the preceding write completes. The old prefetch
    // path would retain the placeholder END instead of the new COPY.
    AxiMemory program_load;
    uint8_t encoded[16];
    Instruction{OP_VEC_COPY,0,out,in,0,0,1}.pack(encoded);
    for(unsigned i=0;i<16;++i)program_load.mem[0x12350000+i]=encoded[i];
    result=run_npu_program_test<Vnpu_dma>(
        "dma_instruction", {load(0x12350000,0xF610,16), {OP_END}, {OP_END}},
        {{in,0x42},{out,sentinel}},
        [&](Vnpu_dma& top){
            const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
            bool ok=!program_load.failed&&program_load.reads.size()==16&&program_load.read_transactions==std::vector<std::tuple<uint32_t,unsigned,unsigned>>{{0x12350000,2,8}}&&sram[out]==0x42;
            if(ok)std::cout<<"PASS: DMA-written instruction fetched after engine completion\n";
            else std::cerr<<"FAIL: stale instruction fetched before preceding DMA completed\n";
            return ok;
        },3000,[&](Vnpu_dma&top,unsigned cycle){program_load.step(top,cycle);});
    if(result)return result;
    // Exercise word-assembled instructions crossing both SRAM-word
    // boundaries at every nonzero byte lane. The public compiler remains
    // aligned; RTL must not assemble the wrong opcode/operand on a host
    // supplied unaligned instruction base.
    for(unsigned lane=1;lane<8;++lane) {
        const std::string name="unaligned_ucode_lane_"+std::to_string(lane);
        result=run_npu_program_test<Vnpu_dma>(
            name.c_str(), {{OP_VEC_COPY,0,out,in,0,0,1},{OP_END}},
            {{in,0x42},{out,sentinel}},
            [&](Vnpu_dma& top) {
                const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                return sram[out]==0x42;
            },1000,{}, {},0xeff8+lane);
        if(result)return result;
    }
    std::cout<<"PASS: exact instructions at all seven unaligned SRAM byte lanes crossing a depth-bank boundary\n";
    // Long aligned read bursts exercise ARLEN=255, the 4KiB boundary,
    // the exact narrow final byte, and RRESP drain in the middle of a
    // full-size burst. Writes deliberately retain their prior cap.
    for(bool inject_fault:{false,true}) {
        constexpr uint32_t src=0x1234fff8;
        constexpr uint16_t local=0x4000;
        constexpr unsigned count=4105;
        AxiMemory bus;bus.stream_reads=true;
        if(inject_fault)bus.read_error_addr=src+8+128*8;
        std::vector<std::pair<uint16_t,uint8_t>> init={{local-1,sentinel},{local+count,sentinel},{out,sentinel}};
        for(unsigned i=0;i<count;++i){init.emplace_back(local+i,sentinel);bus.mem[src+i]=uint8_t(i*37+11);}
        result=run_npu_program_test<Vnpu_dma>(
            inject_fault?"max_read_fault":"max_read_4k",
            {load(src,local,count),{OP_VEC_COPY,0,out,local,0,0,1},{OP_END}},
            init,[&](Vnpu_dma& top){
                const SramByteView sram{top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem};
                std::vector<std::tuple<uint32_t,unsigned,unsigned>> want={{src,1,8},{src+8,256,8}};
                if(!inject_fault){want.emplace_back(src+2056,256,8);want.emplace_back(src+4104,1,1);}
                bool ok=!bus.failed&&!bus.read_addr&&bus.read_transactions==want&&
                    sram[local-1]==sentinel&&sram[local+count]==sentinel&&
                    bool(status(top)&4)==inject_fault;
                const unsigned committed=inject_fault?8+128*8:count;
                const unsigned drained=inject_fault?8+256*8:count;
                ok &= bus.reads.size()==drained;
                for(unsigned i=0;i<count;i++)
                    ok &= sram[local+i]==(i<committed?bus.mem[src+i]:sentinel);
                ok &= sram[out]==(inject_fault?sentinel:bus.mem[src]);
                if(!ok)std::cerr<<"FAIL: maximum ARLEN, boundary, tail or long-burst error drain\n";
                return ok;
            },25000,[&](Vnpu_dma& top,unsigned cycle){bus.step(top,cycle);});
        if(result)return result;
    }
    std::cout<<"PASS: 256-beat read bursts, 4KiB boundaries, narrow tail, and mid-burst fault drain\n";
    if(int rc=streaming_load_cases())return rc;
    return overlap_cases();
}
