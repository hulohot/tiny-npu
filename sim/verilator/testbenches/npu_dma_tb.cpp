// Top-level microcode-controlled DMA tests against a byte-addressed AXI slave.
// No host writes to SRAM after initialization: only DUT DMA/ALU may modify it.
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
            const auto& sram = top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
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

    // A failing read must not write SRAM or execute following instructions.
    AxiMemory read_fault;
    read_fault.read_error = true;
    read_fault.mem[external_in] = 0x42;
    result = run_npu_program_test<Vnpu_dma>(
        "dma_read_error", {load(external_in, in, 1), {OP_VEC_COPY, 0, out, in, 0, 0, 1}, {OP_END}},
        {{in, sentinel}, {out, 0x5A}},
        [&](Vnpu_dma& top) {
            const auto& sram = top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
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
            const auto& sram = top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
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
    for(unsigned i=0;i<16;++i)program_load.mem[external_in+i]=encoded[i];
    result=run_npu_program_test<Vnpu_dma>(
        "dma_instruction", {load(external_in,0xF610,16), {OP_END}, {OP_END}},
        {{in,0x42},{out,sentinel}},
        [&](Vnpu_dma& top){
            const auto& sram=top.rootp->npu_top__DOT__sram__DOT__sram0__DOT__mem;
            bool ok=!program_load.failed&&program_load.reads.size()==16&&sram[out]==0x42;
            if(ok)std::cout<<"PASS: DMA-written instruction fetched after engine completion\n";
            else std::cerr<<"FAIL: stale instruction fetched before preceding DMA completed\n";
            return ok;
        },3000,[&](Vnpu_dma&top,unsigned cycle){program_load.step(top,cycle);});
    return result;
}
