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
- `test_npu_vector`: `9cdd52af658922ad6500ccd2ab2986ffdc694a955a01c18983b040af1131d508`
- `test_npu_dma`: `7244b700e6afa849d2da530852b35e7d061031b6944cc6e5cf18b35778d8caf9`
- `test_npu_gemm`: `29f1aab32e0d33638e803b8c95b498177df0495ffc44bed6fcdea5cd34028e56`

- `test_npu_gelu`: `0e4a7e1ea06aa7f5ba884e0fa1700e3a640c6eae8c1c4cf825c197bfba4d7bad`

- `test_npu_layernorm`: `b027c44856da5fae821cfea4b36a64fbb7a26ae5f8e723869cbdecf487329839`

- `test_npu_softmax`: `296d12d677fb7a7659696be22a65802be3058361827e91bc510e6e812265552a`

- `test_npu_transformer`: `cdd16ea6d4d2d9360bb4b6ad73ccda6688f95ec3d2bcfc1136c973cf5fc6c9c0`

- `test_npu_packed`: `81567531a49fb3973933a9bb51a1ae32ad6c291c77f8dfb569d3cf0e9bea879d`

The instruction fetch now serializes sixteen synchronous SRAM bytes and waits for engine completion before each fetch. Cycle counts in top-level test output change intentionally; the controller and DMA tests also add response-delay, launch-window, and DMA-written instruction regressions. Numerical golden checks are unchanged and all deterministic hashes are stable across repeated runs. Isolated SRAM and controller Yosys checks pass, not full-chip mapped synthesis.

- `test_npu_axil`: `b6354b19f4b1bf1573eac33f71de430d80da7f9e44340b8da5f6874646d2eddb`

AXI-Lite host transactions now consume address/data and response handshakes, shifting the deterministic DMA stall phase and measured top-level cycle counts. The new AXI-Lite regression joins the stable baseline; golden numerical checks remain unchanged.

The column-bank array refactor adds signed randomized, cycle-level and 3×3 parameterized array regressions. Only the expanded array test output hash and new small-parameter test entry change; every pre-existing top-level and numerical regression hash is unchanged.

The GEMM wrapper bank refactor expands the standalone top-level GEMM golden program (irregular multi-tiles, signed wraparound and K=0 accumulation). The expanded test passes both prior and new RTL at identical 47,463 cycles. Only that test hash changes; other deterministic hashes are unchanged.

The packed regression now emits cycle-accounted profiles and checks launch counts, fetch requests and DMA byte totals against the program; no RTL or cycle counts changed. See [throughput profile](../docs/THROUGHPUT.md).

Partial-tile GEMM loading reduces cycle counts on irregular shapes. The GEMM test independently verifies the exact A/B request and capture counts, and numeric outputs remain bit-exact. The benchmark hashes reflect the intended cycle and profiling output changes.

DMA now transfers aligned 64-bit beats and exact byte heads/tails. DMA regressions add all DDR offsets, mixed lengths and wide response faults; cycle and profile hashes change intentionally, numerical results are unchanged.

DMA store gathers bytes with consecutive synchronous SRAM reads. The regression independently observes the request addresses and checks one request per byte and adjacent read edges within each full beat. Output hashes change with the measured cycles, not numerical data.

GEMM operand reads now pipeline within each tile row. Exact operand addresses, counts and consecutive read edges are independently checked; numeric goldens are unchanged, and hashes reflect intentional cycle/profile output changes.

DMA load aligned bursts now coalesce address requests while preserving accepted byte/beat order. Expanded DMA regressions verify bounds, response draining, malformed last markers and status/relaunch; cycle and profile hashes change intentionally.

DMA stores now use bounded aligned write bursts with strict beat order, WLAST, response and fault/relaunch checks. The profile checks AW/W/B counts separately; numerical goldens remain unchanged, and hashes reflect intended cycle/profile output changes.

Hardware token selection adds signed cross-tile argmax fixtures, including ties, single-token vocabularies, partial tiles, high token IDs and reset between reductions. Only GEMM and packed test output hashes change; all existing full-logit cycles remain intact.

Workspace reuse adds three packed fixtures (deep audited stack, audited full logits, production greedy). The prior 13 packed fixtures retain byte-identical output; only the packed benchmark hash changes.

Compact workspace adds two packed fixtures (8-layer 16-head audited greedy and smaller multihead hidden output). The prior 16 fixture output bytes are unchanged; only the packed benchmark hash changes.

COPY2D adds a direct strided-copy regression and two batched-head packed fixtures. All 18 prior packed fixture output bytes are bit-identical; only vector and packed test hashes change.

Masked 64-bit SRAM writes accelerate DDR loads; DMA, transformer and packed profile hashes change intentionally while the other hashes and independent numerical checks remain unchanged.

If outputs change, update this file in the same PR and explain why.
