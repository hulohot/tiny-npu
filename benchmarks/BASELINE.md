# Deterministic Baseline

Generated using Verilator 5.032 and the following commands:

```bash
make rebuild
make test
make benchmark-deterministic
```

Current expected output hashes (`benchmarks/results/deterministic_summary.csv`):

- `test_mac_unit`: `1d5c5c4870c7acae25bc9a05c514895ae03193c695a27fb92d1c98482433f9aa`
- `test_systolic_array`: `26de8d5c4107e164b232031c46a8d89e8b66d69eb7a9157008080521b95e4ce4`
- `test_systolic_small_param`: `ab4eb16ee3691e9e12fa6e8d2c860ebdaa206101ab652013d950391f69f0b830`
- `test_npu_smoke`: `24df99b0b4144a22819a8878de9e2fa553c114387122b152129c2fdcb6767b6a`
- `test_integration`: `aa0ae7d64c858a8149b00fbc738a6fc40a22424d7488fa92e17df47f7ea628c8`
- `test_gpt2_block`: `dea8e5f8c9f47f7764ffe1baba3226e5510b31de7ae497b1f49e274f74ef0d4b`
- `test_microcode_controller`: `bd127a9375827f477be43c08a787c8963b4acb8697172c6d3708f687877d10fe`
- `test_npu_vector`: `9cdd52af658922ad6500ccd2ab2986ffdc694a955a01c18983b040af1131d508`
- `test_npu_dma`: `e152c86020eccd256746393c5635472d3c4202e59301fda0217d2cd690005c3e`
- `test_npu_gemm`: `b8f82e554e928636a57fcc4fc063142e6720884afef506f1c69174fb0469d222`

- `test_npu_gelu`: `22fdf61df74ee0fed1a1b1e184fcf42aa79ac2992e3e92c304e55f6ec1f615dc`

- `test_npu_layernorm`: `b027c44856da5fae821cfea4b36a64fbb7a26ae5f8e723869cbdecf487329839`

- `test_npu_softmax`: `2c9f6de06ff61f325580c419b3b629cbf0341b54ce048286c1a59b13d430ea61`

- `test_npu_transformer`: `5c3362309b8955be232d081093fd524db7e181da522a0c72ff58d4a8dcee36ae`

- `test_npu_packed`: `79b6bda113bd02134aabd30b94dd8c55e6006b2e6c76a80401894e4d55085def`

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

Word-wide GEMM operand reads and direct array column loading accelerate both conventional and transposed matrices. Array tests cover both load orientations and the GEMM test checks exact chunk addresses and independently unaligned operands. Changed cycle/profile and expanded test output hashes are intentional; numerical goldens remain bit-exact.

The opt-in GEMM/LOAD prefetch path adds directed numerical, range-hazard, write-contention, fault, self-modifying-code, END and length-exhaustion checks and two packed vocabulary fixtures. Only the expanded DMA and packed regression logs change; serial regressions retain their previous hashes.

Elastic DDR load commits and matched-lane DDR packing improve throughput. Expanded continuous-stream, fault, overlap, aligned/irregular payload and cache regressions retain exact numerical results. DMA, transformer and packed output hashes change due to cycle/profile and directed fixture changes.

If outputs change, update this file in the same PR and explain why.
