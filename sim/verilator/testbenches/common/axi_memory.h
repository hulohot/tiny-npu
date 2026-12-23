#pragma once
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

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

    template <typename Top>
    void step(Top& top, unsigned cycle) {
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
