#pragma once
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

// Independent cycle-level golden model. Bubbles skip a timeline slot,
// weights loaded at a compute edge become visible on the next edge.
template<class Top, unsigned N>
void run_array_index_checks() {
    Top top;
    std::mt19937 rng(0xB16B00B5u + N);
    auto require=[](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    auto tick=[&] {
        top.clk=0; top.eval(); top.clk=1; top.eval();
    };
    auto reset=[&] {
        top.rst_n=0; top.load_weights=0; top.load_columns=0; top.start_compute=0;
        top.clear_acc=0; top.activation_valid=0; top.weight_row=0;
        for(unsigned r=0;r<N;++r) {
            top.weight_in[r]=0; top.activation_in[r]=0; top.partial_sum_in[r]=0;
        }
        tick(); tick(); top.rst_n=1; tick();
        require(!top.busy&&!top.result_valid,"array reset did not idle");
    };
    auto byte=[&] { return int(rng()&255u)-128; };
    std::array<std::array<int,N>,N> B{};
    std::array<std::array<int,N>,N> A{};
    std::array<std::array<uint32_t,N>,N> expected{};
    auto set_row=[&](unsigned r) {
        top.weight_row=r; top.load_weights=1;
        for(unsigned c=0;c<N;++c) {
            int& v=top.load_columns?B[c][r]:B[r][c];
            v=byte(); top.weight_in[c]=uint8_t(v);
        }
        tick(); top.load_weights=0;
    };

    auto run=[&](bool bubbles, bool rewrite, bool init_weights) {
        if(init_weights) {
            // Load rows in reverse order to exercise explicit row decode.
            for(unsigned k=N;k>0;--k) set_row(k-1);
            // Non-power-of-two configurations have an unused row encoding.
            if constexpr ((N & (N-1)) != 0) {
                top.load_weights=1; top.weight_row=N;
                for(unsigned c=0;c<N;++c)top.weight_in[c]=0x5a;
                tick(); top.load_weights=0;
            }
        }
        for(unsigned r=0;r<N;++r) {
            uint32_t bias=r==0?0x7fffffffu:(r==1?0x80000000u:rng());
            top.partial_sum_in[r]=bias;
            for(unsigned c=0;c<N;++c) {
                A[r][c]=byte(); expected[r][c]=bias;
            }
        }
        // Both asserted: start initializes from partial sums (not zero).
        top.start_compute=1; top.clear_acc=1; tick();
        top.start_compute=0; top.clear_acc=0;
        require(top.busy&&!top.result_valid,"start timeline");
        for(unsigned cycle=0;cycle<2*N;++cycle) {
            require(top.busy&&!top.result_valid,"premature array output");
            bool valid=!bubbles || cycle%5!=2;
            top.activation_valid=valid;
            for(unsigned r=0;r<N;++r) {
                bool active=cycle>=r && cycle-r<N;
                int value=active?A[r][cycle-r]:byte();
                top.activation_in[r]=uint8_t(value);
                if(valid&&active) {
                    for(unsigned c=0;c<N;++c)
                        expected[r][c]+=uint32_t(value*B[cycle-r][c]);
                }
            }
            // Exercise simultaneous read/write of one active weight row.
            if(rewrite&&cycle==1) set_row(1);
            else tick();
        }
        top.activation_valid=0;
        for(unsigned col=0;col<N;++col) {
            require(top.busy&&top.result_valid,"missing output column");
            for(unsigned r=0;r<N;++r)
                require(uint32_t(top.result_out[r])==expected[r][col],
                        "array indexed weight/output numerical mismatch");
            tick();
        }
        require(!top.busy&&!top.result_valid,"array output did not end");
    };

    reset();
    for(unsigned trial=0;trial<8;++trial) {
        top.load_columns=(trial>=4);
        run(trial%2,trial%3==0,true);
    }
    // Reuse the loaded weights and start again without implicit reset.
    run(true,false,false);
    // Reset during a computation, then prove all weights were cleared.
    top.start_compute=1; tick(); top.start_compute=0;
    top.activation_valid=1; tick();
    reset(); B={};
    run(false,false,false);
    top.clear_acc=1;tick();top.clear_acc=0;
    for(unsigned r=0;r<N;++r)
        require(top.result_out[r]==0,"idle clear did not clear accumulators");
    top.final();
    std::cout<<"PASS: "<<N<<"x"<<N<<" signed random row/column-loaded array, partial sums, bubbles, overlapping load, reset and ordered output\n";
}
