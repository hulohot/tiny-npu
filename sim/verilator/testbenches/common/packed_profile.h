#pragma once

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

// Match the configured packed RTL limit (default architecture).
#ifndef NPU_CHUNKED_GEMV_MAX_K
#define NPU_CHUNKED_GEMV_MAX_K 4864
#endif

// Simulation-only profiling: no new RTL counters or synthesized logic.
// Track engine/fetch cycles plus the explicitly permitted overlap.
// Every edge belongs to one active domain, an allowed two-domain overlap,
// or remaining control overhead.
// Count launch pulses separately from busy cycles.
struct PackedProfile {
    enum Engine { GEMM, SOFTMAX, LAYERNORM, GELU, VECTOR, DMA_LOAD, DMA_STORE, NUM_ENGINES };
    static constexpr const char* names[] = {
        "gemm", "softmax", "layernorm", "gelu", "vector", "dma_load", "dma_store"
    };
    std::array<uint64_t, NUM_ENGINES> busy{}, starts{};
    uint64_t total=0, fetch=0, fetch_requests=0, control=0, overlap=0;
    uint64_t gemm_dma_overlap=0,gemm_fetch_overlap=0,unexpected_overlap=0;
    uint64_t precision_winner_writes=0,unpack_byte_writes=0,unpack_word_writes=0;
    uint64_t read_bytes=0, write_bytes=0, ar=0, aw=0, r=0, w=0, b=0, expected_r=0, rlast=0, expected_w=0, wlast=0;
    // Cycles blocked at each channel (includes memory response latency).
    std::array<uint64_t, 5> waits{};
    // GEMM state histogram identifies SRAM/tile overhead vs array work.
    std::array<uint64_t,32> gemm_states{};

    template <typename Top>
    void observe(Top& top) {
        const auto& root=*top.rootp;
        const unsigned dma=root.npu_top__DOT__dma_direction ? DMA_STORE : DMA_LOAD;
        const std::array<bool,NUM_ENGINES> active={
            root.npu_top__DOT__gemm__DOT__state!=0,
            root.npu_top__DOT__softmax__DOT__state!=0,
            root.npu_top__DOT__layernorm__DOT__state!=0,
            root.npu_top__DOT__gelu__DOT__state!=0,
            root.npu_top__DOT__vec__DOT__state!=0,
            dma==DMA_LOAD && root.npu_top__DOT__dma__DOT__state!=0,
            dma==DMA_STORE && root.npu_top__DOT__dma__DOT__state!=0
        };
        starts[GEMM]+=root.npu_top__DOT__gemm_start;
        starts[SOFTMAX]+=root.npu_top__DOT__softmax_start;
        starts[LAYERNORM]+=root.npu_top__DOT__layernorm_start;
        starts[GELU]+=root.npu_top__DOT__gelu_start;
        starts[VECTOR]+=root.npu_top__DOT__vec_start;
        precision_winner_writes+=(root.npu_top__DOT__vec__DOT__state==17);
        unpack_word_writes+=(root.npu_top__DOT__vec__DOT__state==20 && root.npu_top__DOT__vec_wr_word_en);
        unpack_byte_writes+=(root.npu_top__DOT__vec__DOT__state==20 && !root.npu_top__DOT__vec_wr_word_en);
        starts[dma]+=root.npu_top__DOT__dma_start;
        unsigned n=0;
        for(unsigned i=0;i<NUM_ENGINES;++i) {
            busy[i]+=active[i];
            n+=active[i];
        }
        if(active[GEMM]) ++gemm_states.at(root.npu_top__DOT__gemm__DOT__state);
        const bool fetching=root.npu_top__DOT__ucode_rd_en ||
            root.npu_top__DOT__sram__DOT__uc_state!=0 || root.npu_top__DOT__ucode_rd_valid;
        fetch+=fetching;
        fetch_requests+=root.npu_top__DOT__ucode_rd_en;
        n+=fetching;
        overlap+=n>1;
        gemm_dma_overlap+=active[GEMM] && active[DMA_LOAD];
        gemm_fetch_overlap+=active[GEMM] && fetching;
        unexpected_overlap+=n>1 && !(n==2 && active[GEMM] && (active[DMA_LOAD]||fetching));
        control+=n==0;
        ++total;
        if(top.m_axi_arvalid && top.m_axi_arready) {
            ++ar;
            expected_r+=uint64_t(top.m_axi_arlen)+1;
            read_bytes+=(uint64_t(top.m_axi_arlen)+1)<<top.m_axi_arsize;
        }
        if(top.m_axi_awvalid && top.m_axi_awready) { ++aw; expected_w+=uint64_t(top.m_axi_awlen)+1; }
        if(top.m_axi_rvalid && top.m_axi_rready) { ++r; rlast+=top.m_axi_rlast; }
        if(top.m_axi_wvalid && top.m_axi_wready) {
            ++w; wlast+=top.m_axi_wlast;
            for(unsigned lane=0;lane<NPU_WORD_BYTES;++lane) write_bytes+=(top.m_axi_wstrb>>lane)&1;
        }
        if(top.m_axi_bvalid && top.m_axi_bready) ++b;
        waits[0]+=top.m_axi_arvalid&&!top.m_axi_arready;
        waits[1]+=top.m_axi_rready&&!top.m_axi_rvalid;
        waits[2]+=top.m_axi_awvalid&&!top.m_axi_awready;
        waits[3]+=top.m_axi_wvalid&&!top.m_axi_wready;
        waits[4]+=top.m_axi_bready&&!top.m_axi_bvalid;
    }

    bool validate(const std::vector<uint8_t>& program, unsigned measured,
                  size_t expected_reads, size_t expected_writes) const {
        std::array<uint64_t,NUM_ENGINES> expected{};
        uint64_t expected_fast=0, expected_fast_a=0, expected_fast_b=0, expected_fast_write=0, expected_score_write=0, expected_chunked=0, expected_raw_rows=0,expected_precision_writes=0,expected_unpack_words=0,expected_unpack_bytes=0;
        for(size_t i=0;i<program.size();i+=16) {
            switch(program[i]) {
                case 0x01: ++expected[DMA_LOAD]; break;
                case 0x02: ++expected[DMA_STORE]; break;
                case 0x03: {
                    ++expected[GEMM];
                    // Eligible aligned greedy commands must really take the
                    // streaming path, not just pass the token via fallback.
                    const auto u16=[&](unsigned o){ return unsigned(program[i+o]) | (unsigned(program[i+o+1])<<8); };
                    const unsigned flags=program[i+1], a=u16(4), b=u16(6),
                                   n=u16(10), k=u16(12), dst=u16(2);
                    const bool extended=(flags&0x8e)==0x88;
                    const unsigned m=extended ? 1 : u16(8);
                    if(extended && (flags&0x20) && n!=0) ++expected_score_write;
                    const bool raw=(flags&0xf)==0x1;
                    const unsigned output_bytes=raw?4*n:n;
                    const bool safe_write=NPU_WORD_BYTES==8 || (flags&0xf)==0x9 ||
                        (dst+output_bytes+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=b/NPU_WORD_BYTES ||
                        (b+uint64_t(n)*k+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=dst/NPU_WORD_BYTES;
                    const bool chunk_safe=(flags&0xf)==0x9 ||
                        (((dst+output_bytes+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=a/NPU_WORD_BYTES ||
                           (a+k+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=dst/NPU_WORD_BYTES) &&
                         ((dst+output_bytes+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=b/NPU_WORD_BYTES ||
                           (b+uint64_t(n)*k+NPU_WORD_BYTES-1)/NPU_WORD_BYTES<=dst/NPU_WORD_BYTES));
                    const bool chunk_ranges=a+k<=65536 && b+uint64_t(n)*k<=65536 &&
                        dst+((flags&0xf)==0x9?(extended?8:4):output_bytes)<=65536;
                    const bool chunked=k>64 && k<=NPU_CHUNKED_GEMV_MAX_K && n<=32 && chunk_safe && chunk_ranges;
                    if (((flags&0xf)==0x9 || (flags&0xf)==0x3 || (raw && chunked)) && m==1 && n!=0 && k>=8 &&
                        (k<=64 || chunked) && k%8==0 && a%8==0 && b%8==0 && safe_write) {
                        const unsigned step=(k%NPU_WORD_BYTES==0 && a%NPU_WORD_BYTES==0 && b%NPU_WORD_BYTES==0) ? NPU_WORD_BYTES : 8;
                        const unsigned words=k/step;
                        expected_fast+=chunked ? (words+7)/8 : 1;
                        if(chunked && !raw) ++expected_chunked;
                        if(raw) expected_raw_rows+=n;
                        if ((flags&0xf)==0x3) ++expected_fast_write;
                        expected_fast_a+=words;
                        expected_fast_b+=uint64_t(n)*words;
                    }
                    break;
                }
                case 0x04: case 0x08: case 0x09: case 0x0a: case 0x0b: case 0x0c: case 0x0e: case 0x0f: case 0x10: case 0x11: ++expected[VECTOR]; break;
                case 0x14: {
                    ++expected[VECTOR];
                    const auto u16=[&](unsigned o){return unsigned(program[i+o])|(unsigned(program[i+o+1])<<8);};
                    const unsigned a=u16(4),b=u16(6),dst=u16(2),n=u16(10);
                    if(a==dst && a+n<=65536 && b+n<=65536 && (a+n<=b || b+n<=a)) {
                        const unsigned words=(a%NPU_WORD_BYTES==0 && b%NPU_WORD_BYTES==0)?n/NPU_WORD_BYTES:0;
                        expected_unpack_words+=words;expected_unpack_bytes+=n-words*NPU_WORD_BYTES;
                    }
                    break;
                }
                case 0x12: ++expected[VECTOR]; if(program[i+1]&0x20) expected_precision_writes+=12; break;
                case 0x05: case 0x13: ++expected[SOFTMAX]; break;
                case 0x06: case 0x0d: ++expected[LAYERNORM]; break;
                case 0x07: ++expected[GELU]; break;
                default: break;
            }
        }
        uint64_t sum=fetch+control;
        for(auto cycles:busy) sum+=cycles;
        return total==measured && sum==total+overlap && !unexpected_overlap && overlap==gemm_dma_overlap+gemm_fetch_overlap &&
            fetch_requests==program.size()/16 && starts==expected &&
            gemm_states[15]==expected_fast && gemm_states[16]==expected_fast_a &&
            gemm_states[17]>=expected_fast && gemm_states[18]==expected_fast_b &&
            // Six drain edges per selection, plus one for the final
            // quantized SRAM write to commit. Keep exact stream counts.
            gemm_states[19]==6*expected_fast+expected_fast_write+expected_chunked && gemm_states[20]==expected_fast_write &&
            gemm_states[25]==4*expected_score_write && gemm_states[26]==expected_raw_rows && gemm_states[27]==4*expected_raw_rows &&
            precision_winner_writes==expected_precision_writes && unpack_word_writes==expected_unpack_words && unpack_byte_writes==expected_unpack_bytes &&
            read_bytes==expected_reads && write_bytes==expected_writes &&
            expected_r==r && ar==rlast && aw==b && expected_w==w && aw==wlast;
    }

    void print() const {
        std::cout<<"PROFILE total="<<total<<" fetch="<<fetch<<" control="<<control
                 <<" fetch_requests="<<fetch_requests<<" overlap="<<overlap<<'\n';
        if(overlap)std::cout<<"PROFILE overlap gemm_dma="<<gemm_dma_overlap
                            <<" gemm_fetch="<<gemm_fetch_overlap<<" unexpected="<<unexpected_overlap<<'\n';
        for(unsigned i=0;i<NUM_ENGINES;++i)
            std::cout<<"PROFILE "<<names[i]<<" cycles="<<busy[i]<<" launches="<<starts[i]<<'\n';
        std::cout<<"PROFILE AXI read_bytes="<<read_bytes<<" write_bytes="<<write_bytes
                 <<" AR="<<ar<<" R="<<r<<" AW="<<aw<<" W="<<w<<" B="<<b
                 <<" waits_AR="<<waits[0]<<" waits_R="<<waits[1]
                 <<" waits_AW="<<waits[2]<<" waits_W="<<waits[3]<<" waits_B="<<waits[4]<<'\n';
        std::cout<<"PROFILE GEMM state_cycles";
        for(unsigned i=1;i<gemm_states.size();++i) std::cout<<' '<<i<<'='<<gemm_states[i];
        std::cout<<'\n';
    }
};
