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

struct AxiMemory {
    std::map<uint32_t, uint8_t> mem;
    std::vector<uint32_t> reads, writes;
    std::optional<uint32_t> read_addr, write_addr;
    bool r_valid = false, b_pending = false, b_valid = false;
    bool read_error = false, write_error = false, failed = false;
    using AddrBeat = std::tuple<uint32_t, unsigned, unsigned, unsigned>;
    using DataBeat = std::tuple<uint64_t, unsigned, unsigned>;
    std::optional<AddrBeat> stalled_ar, stalled_aw;
    std::optional<DataBeat> stalled_w;

    void fail(const char* reason) {
        if (!failed) std::cerr << "FAIL: " << reason << '\n';
        failed = true;
    }

    void step(Vnpu_dma& top, unsigned cycle) {
        // Decoupled channels, deterministic backpressure and held responses.
        top.m_axi_arready = !read_addr && cycle % 4 == 1;
        top.m_axi_awready = !write_addr && !b_pending && cycle % 5 == 2;
        top.m_axi_wready = write_addr && cycle % 7 == 3;
        if (read_addr && cycle % 3 == 2) r_valid = true;
        if (b_pending && cycle % 4 == 3) b_valid = true;
        top.m_axi_rvalid = r_valid;
        top.m_axi_rlast = r_valid;
        top.m_axi_rresp = read_error ? 2 : 0;
        top.m_axi_rdata = read_addr ?
            (uint64_t(mem[*read_addr]) << (8 * (*read_addr & 7))) : 0;
        top.m_axi_bvalid = b_valid;
        top.m_axi_bresp = write_error ? 2 : 0;
        top.eval();

        AddrBeat ar{top.m_axi_araddr, top.m_axi_arlen, top.m_axi_arsize, top.m_axi_arburst};
        AddrBeat aw{top.m_axi_awaddr, top.m_axi_awlen, top.m_axi_awsize, top.m_axi_awburst};
        DataBeat w{top.m_axi_wdata, top.m_axi_wstrb, top.m_axi_wlast};
        if (stalled_ar && (!top.m_axi_arvalid || *stalled_ar != ar))
            fail("AR payload changed during stall");
        if (stalled_aw && (!top.m_axi_awvalid || *stalled_aw != aw))
            fail("AW payload changed during stall");
        if (stalled_w && (!top.m_axi_wvalid || *stalled_w != w))
            fail("W payload changed during stall");
        stalled_ar = top.m_axi_arvalid && !top.m_axi_arready ? std::optional(ar) : std::nullopt;
        stalled_aw = top.m_axi_awvalid && !top.m_axi_awready ? std::optional(aw) : std::nullopt;
        stalled_w = top.m_axi_wvalid && !top.m_axi_wready ? std::optional(w) : std::nullopt;

        if (top.m_axi_arvalid && top.m_axi_arready) {
            if (top.m_axi_arlen || top.m_axi_arsize || top.m_axi_arburst != 1)
                fail("Expected a single narrow byte read");
            read_addr = top.m_axi_araddr;
            reads.push_back(*read_addr);
        }
        if (top.m_axi_rvalid && top.m_axi_rready) {
            read_addr.reset(); r_valid = false;
        }
        if (top.m_axi_awvalid && top.m_axi_awready) {
            if (top.m_axi_awlen || top.m_axi_awsize || top.m_axi_awburst != 1)
                fail("Expected a single narrow byte write");
            write_addr = top.m_axi_awaddr;
        }
        if (top.m_axi_wvalid && top.m_axi_wready) {
            if (!write_addr) { fail("Write data without address"); return; }
            unsigned lane = *write_addr & 7;
            if (top.m_axi_wstrb != (1U << lane) || !top.m_axi_wlast)
                fail("Incorrect byte strobe or WLAST");
            mem[*write_addr] = static_cast<uint8_t>(top.m_axi_wdata >> (8 * lane));
            writes.push_back(*write_addr);
            write_addr.reset(); b_pending = true;
        }
        if (top.m_axi_bvalid && top.m_axi_bready) {
            b_valid = false; b_pending = false;
        }
    }
};

static uint32_t status(Vnpu_dma& top) {
    top.s_axi_araddr = 4;
    top.eval();
    return top.s_axi_rdata;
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
    return result;
}
