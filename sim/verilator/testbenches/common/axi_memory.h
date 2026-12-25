#pragma once
#include <cstdint>
#include <array>
#ifndef NPU_WORD_BYTES
#define NPU_WORD_BYTES 8
#endif
static constexpr unsigned npu_word_bytes = NPU_WORD_BYTES;
#include <iostream>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

struct AxiMemory {
    std::map<uint32_t, uint8_t> mem;
    std::vector<uint32_t> reads, writes;
    std::optional<uint32_t> read_addr, write_addr;
    unsigned read_size=1, write_size=1, read_remaining=0, write_remaining=0;
    // Record address transactions separately from accepted data beats.
    std::vector<std::tuple<uint32_t,unsigned,unsigned>> read_transactions, write_transactions;
    std::optional<uint32_t> early_last_addr, late_last_addr;
    unsigned read_backpressure=0, write_backpressure=0, write_responses=0;
    std::vector<std::pair<uint32_t,unsigned>> read_beats, write_beats;
    std::optional<uint32_t> read_error_addr, write_error_addr;
    bool b_error=false;
    bool r_valid = false, b_pending = false, b_valid = false;
    bool stream_reads = false; // Directed peak-bandwidth test; normal stalls unchanged.
    bool read_error = false, write_error = false, failed = false;
    using AddrBeat = std::tuple<uint32_t, unsigned, unsigned, unsigned>;
    using DataBeat = std::tuple<std::array<uint8_t,NPU_WORD_BYTES>, unsigned, unsigned>;
    std::optional<AddrBeat> stalled_ar, stalled_aw;
    std::optional<DataBeat> stalled_w;

    void fail(const char* reason) {
        if (!failed) std::cerr << "FAIL: " << reason << '\n';
        failed = true;
    }

    template <typename Word>
    static uint8_t get_byte(const Word& word, unsigned i) {
        if constexpr (NPU_WORD_BYTES==8) return uint8_t(word >> (8*i));
        else return uint8_t(word[i/4] >> (8*(i%4)));
    }
    template <typename Word>
    static void clear_word(Word& word) {
        if constexpr (NPU_WORD_BYTES==8) word=0;
        else for(unsigned i=0;i<NPU_WORD_BYTES/4;++i) word[i]=0;
    }
    template <typename Word>
    static void set_byte(Word& word, unsigned i, uint8_t val) {
        if constexpr (NPU_WORD_BYTES==8) word |= uint64_t(val) << (8*i);
        else word[i/4] |= uint32_t(val) << (8*(i%4));
    }
    template <typename Top>
    void step(Top& top, unsigned cycle) {
        // Decoupled channels, deterministic backpressure and held responses.
        top.m_axi_arready = !read_addr && cycle % 4 == 1;
        top.m_axi_awready = !write_addr && !b_pending && cycle % 5 == 2;
        top.m_axi_wready = write_addr && cycle % 7 == 3;
        if (read_addr && (stream_reads || cycle % 3 == 2)) r_valid = true;
        if (b_pending && cycle % 4 == 3) b_valid = true;
        top.m_axi_rvalid = r_valid;
        top.m_axi_rlast = r_valid && ((early_last_addr && read_addr==early_last_addr) ||
            (read_remaining==1 && !(late_last_addr && read_addr==late_last_addr)));
        top.m_axi_rresp = (read_error || (read_error_addr && read_addr==read_error_addr)) ? 2 : 0;
        clear_word(top.m_axi_rdata);
        if(read_addr) for(unsigned i=0;i<read_size;++i)
            set_byte(top.m_axi_rdata,(*read_addr+i)&(NPU_WORD_BYTES-1),mem[*read_addr+i]);
        top.m_axi_bvalid = b_valid;
        top.m_axi_bresp = b_error ? 2 : 0;
        top.eval();

        AddrBeat ar{top.m_axi_araddr, top.m_axi_arlen, top.m_axi_arsize, top.m_axi_arburst};
        AddrBeat aw{top.m_axi_awaddr, top.m_axi_awlen, top.m_axi_awsize, top.m_axi_awburst};
        std::array<uint8_t,NPU_WORD_BYTES> write_word{};
        for(unsigned i=0;i<NPU_WORD_BYTES;++i)write_word[i]=get_byte(top.m_axi_wdata,i);
        DataBeat w{write_word, top.m_axi_wstrb, top.m_axi_wlast};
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
            read_size=1U<<top.m_axi_arsize;
            read_remaining=unsigned(top.m_axi_arlen)+1;
            if (top.m_axi_arburst!=1 || read_remaining>256 ||
                (top.m_axi_arsize==0 && read_remaining!=1) ||
                (top.m_axi_arsize!=0 && (read_size!=NPU_WORD_BYTES || (top.m_axi_araddr&(NPU_WORD_BYTES-1)))) ||
                (top.m_axi_araddr&0xfff)+read_size*read_remaining>4096)
                fail("Invalid aligned read burst or narrow byte read");
            read_addr = top.m_axi_araddr;
            read_transactions.emplace_back(*read_addr,read_remaining,read_size);
        }
        if(top.m_axi_rvalid && !top.m_axi_rready) ++read_backpressure;
        if (top.m_axi_rvalid && top.m_axi_rready) {
            if(!read_addr || !read_remaining) { fail("R handshake without outstanding read"); return; }
            read_beats.emplace_back(*read_addr,read_size);
            for(unsigned i=0;i<read_size;++i) reads.push_back(*read_addr+i);
            if(top.m_axi_rlast) {read_addr.reset(); read_remaining=0;}
            else {
                *read_addr+=read_size;
                // Fault injection: a late RLAST extends the response by
                // one beat, after the planned final data beat.
                if(read_remaining>1) --read_remaining;
            }
            r_valid=false;
        }
        if (top.m_axi_awvalid && top.m_axi_awready) {
            write_size=1U<<top.m_axi_awsize;
            write_remaining=unsigned(top.m_axi_awlen)+1;
            if (top.m_axi_awburst!=1 || write_remaining>16 ||
                (top.m_axi_awsize==0 && write_remaining!=1) ||
                (top.m_axi_awsize!=0 && (write_size!=NPU_WORD_BYTES || (top.m_axi_awaddr&(NPU_WORD_BYTES-1)))) ||
                (top.m_axi_awaddr&0xfff)+write_size*write_remaining>4096)
                fail("Invalid aligned write burst or narrow byte write");
            write_addr = top.m_axi_awaddr;
            write_transactions.emplace_back(*write_addr,write_remaining,write_size);
            b_error=false;
        }
        if(top.m_axi_wvalid && !top.m_axi_wready) ++write_backpressure;
        if (top.m_axi_wvalid && top.m_axi_wready) {
            if (!write_addr || !write_remaining) { fail("Write data without address"); return; }
            unsigned lane = *write_addr & (NPU_WORD_BYTES-1);
            const unsigned strobe=write_size==NPU_WORD_BYTES ? uint32_t((uint64_t(1)<<NPU_WORD_BYTES)-1) : 1U<<lane;
            if (top.m_axi_wstrb != strobe || bool(top.m_axi_wlast)!=(write_remaining==1))
                fail("Incorrect byte strobe or WLAST");
            write_beats.emplace_back(*write_addr,write_size);
            for(unsigned i=0;i<write_size;++i) {
                mem[*write_addr+i] = write_word[(lane+i)&(NPU_WORD_BYTES-1)];
                writes.push_back(*write_addr+i);
            }
            // A B response describes the entire burst. In this model all
            // accepted W data is committed even if the response is an error.
            b_error |= write_error || (write_error_addr && write_addr==write_error_addr);
            if(--write_remaining==0) {
                write_addr.reset();
                b_pending=true;
            } else *write_addr+=write_size;
        }
        if (top.m_axi_bvalid && top.m_axi_bready) {
            b_valid = false; b_pending = false; ++write_responses;
        }
    }
};
