#include <cstdint>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include <verilated.h>

#include "Vvec_engine.h"

static void tick(Vvec_engine* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vvec_engine;
    dut->mul_q4=0;

    dut->clk = 0;
    dut->rst_n = 0;
    dut->start = 0;
    dut->operation = 0b001;  // VEC_ADD
    dut->num_elements = 3;
    dut->immediate = 0;
    dut->data_a_valid = 0;
    dut->data_b_valid = 0;
    dut->data_a_in = 0;
    dut->data_b_in = 0;

    tick(dut);
    tick(dut);
    dut->rst_n = 1;
    tick(dut);

    dut->start = 1;
    tick(dut);
    dut->start = 0;

    // A binary operation must wait until both input samples are valid.
    dut->data_a_valid = 1;
    dut->data_b_valid = 0;
    dut->data_a_in = 99;
    dut->data_b_in = 99;
    tick(dut);
    if (dut->out_valid) {
        std::cerr << "FAIL: binary operation consumed an invalid B sample\n";
        delete dut;
        return 1;
    }

    // VEC_ADD: [10,20,30] + [1,2,3] = [11,22,33] (all within INT8 range, no saturation).
    // With the single-stage pipeline fix, data_out is computed in the same cycle as
    // the input arrives, so outputs are captured correctly during the feed loop.
    const int8_t a_vals[3]        = {10, 20, 30};
    const int8_t b_vals[3]        = { 1,  2,  3};
    const int8_t expected_vals[3] = {11, 22, 33};
    std::vector<int8_t> outs;

    for (int i = 0; i < 3; ++i) {
        dut->data_a_valid = 1;
        dut->data_b_valid = 1;
        dut->data_a_in = static_cast<uint8_t>(a_vals[i]);
        dut->data_b_in = static_cast<uint8_t>(b_vals[i]);
        tick(dut);
        if (dut->out_valid) outs.push_back(static_cast<int8_t>(dut->data_out));
    }

    dut->data_a_valid = 0;
    dut->data_b_valid = 0;
    for (int i = 0; i < 8; ++i) {
        tick(dut);
        if (dut->out_valid) outs.push_back(static_cast<int8_t>(dut->data_out));
    }

    if (outs.size() != 3) {
        std::cerr << "FAIL: expected 3 output samples\n";
        delete dut;
        return 1;
    }
    for (int i = 0; i < 3; ++i) {
        if (outs[i] != expected_vals[i]) {
            std::cerr << "FAIL: VEC_ADD output mismatch\n";
            delete dut;
            return 1;
        }
    }

    // Q4 multiply must saturate the full rounded product, not truncate before saturation.
    for(bool q4:{false,true,false}) {
        dut->operation=0b010; dut->mul_q4=q4; dut->num_elements=8; dut->start=1;
        tick(dut); dut->start=0;
        const int a[8]={-128,127,-128,127,19,-19,8,-8};
        const int b[8]={-128,127,127,-128,8,8,1,1};
        for(int i=0;i<8;i++){
            dut->data_a_in=uint8_t(a[i]);dut->data_b_in=uint8_t(b[i]);
            dut->data_a_valid=1;dut->data_b_valid=1;tick(dut);
            int want=std::clamp(int(std::floor(double(a[i]*b[i])/(q4?16:128)+0.5)),-128,127);
            if(!dut->out_valid||dut->data_out!=uint8_t(want)) {
                std::cerr<<"FAIL: multiply format/saturation"<<std::endl; delete dut; return 1;
            }
        }
        dut->data_a_valid=0;dut->data_b_valid=0;
        for(int i=0;i<4;i++)tick(dut);
    }
    std::cout << "vec_engine_tb: PASS" << std::endl;

    dut->final();
    delete dut;
    return 0;
}
