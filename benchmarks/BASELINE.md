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
- `test_npu_gemm`: `0cb9ac4b6c3c55d3820e9d0a53ae4b05fc89c896b872645c5995aafd5bb6b937`

- `test_npu_gelu`: `ce1c3340f61c3192bf01f74f6bc9e1192cb3bc8b5a15e04992a1c9b4082aed19`

- `test_npu_layernorm`: `b027c44856da5fae821cfea4b36a64fbb7a26ae5f8e723869cbdecf487329839`

- `test_npu_softmax`: `cfa7bf66432ced7c579a2e89969f282f95025f244615b077518c9561a2490be2`

- `test_npu_transformer`: `719bd80a2cfb81c99831fbba23bb4c6fff865089a103196d1083b64724e48384`

- `test_npu_packed`: `cc4455adcf2c995744c8beec3f314997c7dbb020630e2c10f1b2ac0fb9f4424b`

The instruction fetch now serializes sixteen synchronous SRAM bytes and waits for engine completion before each fetch. Cycle counts in top-level test output change intentionally; the controller and DMA tests also add response-delay, launch-window, and DMA-written instruction regressions. Numerical golden checks are unchanged and all deterministic hashes are stable across repeated runs. Isolated SRAM and controller Yosys checks pass, not full-chip mapped synthesis.

- `test_npu_axil`: `b6354b19f4b1bf1573eac33f71de430d80da7f9e44340b8da5f6874646d2eddb`

AXI-Lite host transactions now consume address/data and response handshakes, shifting the deterministic DMA stall phase and measured top-level cycle counts. The new AXI-Lite regression joins the stable baseline; golden numerical checks remain unchanged.

The column-bank array refactor adds signed randomized, cycle-level and 3×3 parameterized array regressions. Only the expanded array test output hash and new small-parameter test entry change; every pre-existing top-level and numerical regression hash is unchanged.

The GEMM wrapper bank refactor expands the standalone top-level GEMM golden program (irregular multi-tiles, signed wraparound and K=0 accumulation). The expanded test passes both prior and new RTL at identical 47,463 cycles. Only that test hash changes; other deterministic hashes are unchanged.

The packed regression now emits cycle-accounted profiles and checks launch counts, fetch requests and DMA byte totals against the program; no RTL or cycle counts changed. See [throughput profile](../docs/THROUGHPUT.md).

If outputs change, update this file in the same PR and explain why.
