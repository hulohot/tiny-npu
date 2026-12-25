#pragma once

#include <filesystem>
#include <algorithm>
#include <functional>
#include <utility>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "npu_utils.h"
#ifndef NPU_WORD_BYTES
#define NPU_WORD_BYTES 8
#endif

// Simulation-only little-endian byte view of actual packed SRAM words.
template<class Words> struct SramByteView {
    const Words& words;
    uint8_t operator[](unsigned address) const {
        if constexpr (NPU_WORD_BYTES==8) return uint8_t(words[address/8] >> (8*(address%8)));
        else return uint8_t(words[address/NPU_WORD_BYTES][(address%NPU_WORD_BYTES)/4] >> (8*(address%4)));
    }
};
template<class Words> SramByteView(const Words&) -> SramByteView<Words>;

inline void write_sram0_words(std::ostream& out, const std::vector<uint8_t>& image) {
    if (image.size()!=65536) throw std::runtime_error("Invalid SRAM0 byte image");
    for(size_t i=0;i<image.size();i+=NPU_WORD_BYTES) {
        for(unsigned lane=NPU_WORD_BYTES;lane>0;--lane)
            out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(image[i+lane-1]);
        out<<'\n';
    }
}

// Keep generated SRAM images separate from other tests (including parallel CTest).
template <typename Top>
int run_npu_program_test(const char* name, const std::vector<Instruction>& program,
                         const std::vector<std::pair<uint16_t, uint8_t>>& initial = {},
                         std::function<bool(Top&)> check_results = {},
                         unsigned max_cycles = 1000,
                         std::function<void(Top&, unsigned)> bus_cycle = {},
                         const std::vector<uint8_t>& raw_program = {},
                         uint32_t base = 0xF600,
                         std::function<void(Top&)> observe_cycle = {},
                         unsigned* measured_cycles = nullptr) {
    namespace fs = std::filesystem;
    if (base<0x1000 || base>0xFFF0) throw std::runtime_error("Invalid instruction base");
    struct RestoreCwd {
        fs::path old;
        ~RestoreCwd() { fs::current_path(old); }
    } restore{fs::current_path()};
    const auto workdir = fs::absolute(std::string(name) + "_mem");
    fs::create_directories(workdir);
    fs::current_path(workdir);
    if (!raw_program.empty() && (!program.empty() || raw_program.size() % 16))
        throw std::runtime_error("Raw program must be whole instructions, not mixed with packed objects");
    const size_t instruction_count = raw_program.empty() ? program.size() : raw_program.size()/16;
    if (base + instruction_count * 16 > 65536) {
        throw std::runtime_error("Program exceeds SRAM capacity");
    }
    std::vector<uint8_t> image(65536, 0);
    for (const auto& entry : initial) {
        if(entry.first>=base && entry.first<base+16*instruction_count) throw std::runtime_error("Initial data overlaps program");
        image[entry.first] = entry.second;
    }
    for (size_t i = 0; i < program.size(); ++i)
        program[i].pack(image.data() + base + i * 16);
    if (!raw_program.empty()) std::copy(raw_program.begin(), raw_program.end(), image.begin()+base);
    {
        std::ofstream sram0("sram0_init.hex");
        std::ofstream sram1("sram1_init.hex");
        write_sram0_words(sram0,image);
        for (unsigned i = 0; i < 8192; ++i) sram1 << "00\n";
        if (!sram0 || !sram1) throw std::runtime_error("Could not write SRAM images");
    }

    Top top;
    top.clk = 0;
    top.rst_n = 0;
    top.s_axi_awvalid = top.s_axi_wvalid = top.s_axi_arvalid = 0;
    top.s_axi_bready = top.s_axi_rready = 1;
    top.m_axi_arready = top.m_axi_rvalid = top.m_axi_rlast = 0;
    top.m_axi_awready = top.m_axi_wready = top.m_axi_bvalid = 0;
    unsigned tick_count = 0;
    bool measuring = false;
    auto tick = [&] {
        top.clk = 0; top.eval();
        if (bus_cycle) bus_cycle(top, tick_count);
        // Observe settled signals just before the measured rising edge.
        if (measuring && observe_cycle) observe_cycle(top);
        ++tick_count;
        top.clk = 1; top.eval();
    };
    for (int i = 0; i < 5; ++i) tick();
    top.rst_n = 1;
    tick();

    auto write = [&](uint32_t addr, uint32_t data) {
        top.s_axi_awvalid = 1;
        top.s_axi_awaddr = addr;
        top.s_axi_wvalid = 1;
        top.s_axi_wdata = data;
        top.s_axi_wstrb = 0xF;
        for (unsigned i=0; i<32; ++i) {
            top.clk = 0; top.eval();
            const bool aw = top.s_axi_awvalid && top.s_axi_awready;
            const bool w = top.s_axi_wvalid && top.s_axi_wready;
            const bool b = top.s_axi_bvalid && top.s_axi_bready;
            const unsigned resp = top.s_axi_bresp;
            tick();
            if (aw) top.s_axi_awvalid = 0;
            if (w) top.s_axi_wvalid = 0;
            if (b) {
                if (resp || top.s_axi_awvalid || top.s_axi_wvalid)
                    throw std::runtime_error("Control register write failed");
                return;
            }
        }
        throw std::runtime_error("Control register write timed out");
    };
    write(0x08, base);
    write(0x0C, instruction_count);
    write(0x00, 1);

    bool saw_busy = false;
    unsigned cycles = 0;
    measuring = true;
    for (; cycles < max_cycles; ++cycles) {
        tick();
        saw_busy |= bool(top.busy);
        if (top.done) break;
    }

    if (measured_cycles) *measured_cycles = cycles + (bool(top.done) ? 1 : 0);
    const bool passed = saw_busy && bool(top.done);
    const bool results_ok = passed && (!check_results || check_results(top));
    top.final();
    if (!passed) {
        std::cerr << "FAIL: program never completed after start\n";
        return 1;
    }
    if (!results_ok) return 1;
    std::cout << "PASS: program finished execution in " << cycles + 1 << " cycles\n";
    return 0;
}
