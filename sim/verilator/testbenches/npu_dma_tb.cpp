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
    auto bursts_for=[](uint32_t addr,unsigned count) {
        std::vector<std::tuple<uint32_t,unsigned,unsigned>> bursts;
        while(count) {
            unsigned size=(addr%8==0 && count>=8)?8:1;
            unsigned beats=size==8?std::min({16u,count/8,(4096u-(addr&4095u))/8}):1;
            bursts.emplace_back(addr,beats,size);
            addr+=size*beats; count-=size*beats;
        }
        return bursts;
    };
    for(unsigned offset=0;offset<8;++offset) {
        AxiMemory wide;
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
            auto tx=bursts_for(src,count),wt=bursts_for(dst,count);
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
                    ok &= fault.read_transactions==expected_tx && fault.read_beats.size()==16 &&
                        fault.reads.size()==128 && !fault.read_addr;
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
    return result;
}
