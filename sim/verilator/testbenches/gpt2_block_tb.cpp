// Legacy GPT-2 test target: currently verifies program launch/completion only.
// A real transformer-block numerical comparison is a separate milestone.
#include <verilated.h>
#include "Vnpu_block.h"
#include "common/npu_program_test.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    std::cout << "=== Program smoke test (not GPT-2 block inference) ===\n";
    return run_npu_program_test<Vnpu_block>("gpt2_smoke", {
        {OP_NOP}, {OP_END}
    });
}
