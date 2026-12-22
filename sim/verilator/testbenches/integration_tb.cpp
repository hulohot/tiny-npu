// Top-level control-path integration: load and execute a microcode program.
#include <verilated.h>
#include "Vnpu_integration.h"
#include "common/npu_program_test.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    std::cout << "=== NPU control-path integration test ===\n";
    return run_npu_program_test<Vnpu_integration>("integration", {
        {OP_NOP}, {OP_BARRIER}, {OP_NOP}, {OP_END}
    });
}
