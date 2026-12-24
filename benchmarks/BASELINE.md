# Deterministic Baseline

Generated using Verilator 5.032 and the following commands:

```bash
make rebuild
make test
make benchmark-deterministic
```

Current expected output hashes (`benchmarks/results/deterministic_summary.csv`):

- `test_mac_unit`: `1d5c5c4870c7acae25bc9a05c514895ae03193c695a27fb92d1c98482433f9aa`
- `test_systolic_array`: `ebbea4f9b10b03354ac38ad673bab162d4a38dd4be12659e58b1bb5d33a9fe87`
- `test_systolic_small_param`: `1233b404d51bf57cf4c93b3f53777c8182838bb2f23bd04fffc61a743fa98586`
- `test_npu_smoke`: `24df99b0b4144a22819a8878de9e2fa553c114387122b152129c2fdcb6767b6a`
- `test_integration`: `aa0ae7d64c858a8149b00fbc738a6fc40a22424d7488fa92e17df47f7ea628c8`
- `test_gpt2_block`: `dea8e5f8c9f47f7764ffe1baba3226e5510b31de7ae497b1f49e274f74ef0d4b`
- `test_microcode_controller`: `bd127a9375827f477be43c08a787c8963b4acb8697172c6d3708f687877d10fe`
- `test_npu_vector`: `04b38d676ab830dbf6de86772cd61f358dd7b72eb8424b911c6a7b534fce5243`
- `test_npu_dma`: `13ca349456070c72ad723c476388823e6ce507f312846eb8a506d2989cac39dd`
- `test_npu_gemm`: `4199b17c7e3ac53ab04b0a410ba3dee3d03312acb60d2f48b32abf840ff2a618`

- `test_npu_gelu`: `1cb1bd34c0cc8047714892cab3d0becbe40c84f0326653503b86401c8667479f`

- `test_npu_layernorm`: `b027c44856da5fae821cfea4b36a64fbb7a26ae5f8e723869cbdecf487329839`

- `test_npu_softmax`: `3ae1cf188917e6659a4a01659807c50eea02954caf9d38597fb1c9d4979202c1`

- `test_npu_transformer`: `e644cb587f9c1b837a18b55c970dcd4c37201b2bae20e3afa18cbf45ad5cd053`

- `test_npu_packed`: `ffd738d52c3a465d54da6ddfc9c9d48e36c503ecb3475c0ff0c02c4b9ebcfb7a`

The instruction fetch now serializes sixteen synchronous SRAM bytes and waits for engine completion before each fetch. Cycle counts in top-level test output change intentionally; the controller and DMA tests also add response-delay, launch-window, and DMA-written instruction regressions. Numerical golden checks are unchanged and all deterministic hashes are stable across repeated runs. Isolated SRAM and controller Yosys checks pass, not full-chip mapped synthesis.

- `test_npu_axil`: `b6354b19f4b1bf1573eac33f71de430d80da7f9e44340b8da5f6874646d2eddb`

AXI-Lite host transactions now consume address/data and response handshakes, shifting the deterministic DMA stall phase and measured top-level cycle counts. The new AXI-Lite regression joins the stable baseline; golden numerical checks remain unchanged.

The column-bank array refactor adds signed randomized, cycle-level and 3×3 parameterized array regressions. Only the expanded array test output hash and new small-parameter test entry change; every pre-existing top-level and numerical regression hash is unchanged.

The GEMM wrapper bank refactor expands the standalone top-level GEMM golden program (irregular multi-tiles, signed wraparound and K=0 accumulation). The expanded test passes both prior and new RTL at identical 47,463 cycles. Only that test hash changes; other deterministic hashes are unchanged.

The packed regression now emits cycle-accounted profiles and checks launch counts, fetch requests and DMA byte totals against the program; no RTL or cycle counts changed. See [throughput profile](../docs/THROUGHPUT.md).

Partial-tile GEMM loading reduces cycle counts on irregular shapes. The GEMM test independently verifies the exact A/B request and capture counts, and numeric outputs remain bit-exact. The benchmark hashes reflect the intended cycle and profiling output changes.

If outputs change, update this file in the same PR and explain why.
