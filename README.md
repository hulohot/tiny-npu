# Tiny NPU: 94.1% fewer cycles per token with a 256-bit memory path

A learning-focused SystemVerilog NPU prototype with Verilator-based regression tests.

[![GitHub Codespaces](https://img.shields.io/badge/GitHub%20Codespaces-Ready-blue?logo=github)](https://codespaces.new/hulohot/tiny-npu)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**9,908,916 → 582,303 simulated cycles/token (17.02× throughput at equal clock).**
The same trained TinyStories GPT-2 3M cached decode at 15 input positions
now preserves the exact token, all eight layer snapshots and all sixteen
K/V tensors with just 64 KiB SRAM. Measurements use Verilator 5.032 and
the same deterministic per-beat AXI stall model; the new wider interface
transfers more bytes per beat. The backward-compatible 64-bit design
keeps its 83.4% cycle reduction. These are not physical Fmax claims.

| Trained decode optimization | Cycles/token |
|---|---:|
| Initial K/V-cached RTL generation | 9,908,916 |
| 64-bit masked SRAM writes | 7,174,976 |
| Word-wide GEMM and transposed column loads | 3,806,260 |
| Double-buffered DDR/GEMM overlap | 2,321,076 |
| Pipelined DDR load beats + aligned weights | 2,041,916 |
| Streaming vocabulary GEMV + word-wide microcode fetch | 1,696,780 |
| Full-length AXI4 read bursts | 1,696,704 |
| Streamed quantized single-token projections | 1,606,712 |
| Pipelined normalization for physical timing | 1,614,232 |
| Registered COPY2D and physical SRAM mux repair | 1,630,512 |
| Fully pipelined streamed GEMV | 1,630,752 |
| Registered vector operands and instruction assembly | 1,639,046 |
| Staged tiled GEMM output writeback (64-bit) | 1,647,986 |
| Configurable 128-bit memory + 16-lane GEMV | 930,223 |
| Configurable 256-bit memory + 32-lane GEMV | **582,303** |

**100 tok/s target reached in a routed timing projection:** the 256-bit RTL
completes in 358,347 cycles/token with continuous eligible AXI reads.
The [full-core routed SKY130 GDS and extracted STA](https://github.com/hulohot/tiny-npu/actions/runs/51859721192)
measure **38.87 MHz** typical-corner Fmax, projecting **108.5 tok/s** (101.5 at
the tested 27.5 ns clock). Setup and hold have zero violations at that
constraint. The deterministic stalled-AXI case projects 66.8 tok/s at Fmax.
100 tok/s requires at least 35.8347 MHz and 363 MB/s sustained read payload
(plus overhead). The same timing-passing engineering layout has **zero router DRC markers**
across all 16 overlapping die regions. 122 antenna-violating nets remain
(88.6% fewer than the original).
The [5% smaller routed die after antenna repair](https://github.com/hulohot/tiny-npu/actions/runs/51848654197)
(34.2 mm², 40.14% core utilization at GRT) reaches 36.46 MHz extracted Fmax,
projecting **101.7 tok/s**, with zero setup and hold endpoint violations
at 27.5 ns, one spacing marker and 343 antenna-violating nets. Neither
layout has foundry signoff; these are projected, not measured silicon rates.

The [engineering progress report](docs/PROGRESS.md) documents the
full architecture roadmap, every major improvement, linked PRs,
verification, and separate historical toy-checkpoint benchmark.
See [throughput and profiling](docs/THROUGHPUT.md) for same-workload
measurements and reproduction details.

See the [representative ECP5 FPGA mapping](docs/FPGA.md) for the actual SRAM, DSP and logic resource baseline and device-fit limit.

The [first physical SKY130 implementation](docs/ASIC.md) contains a real routed 4×4 compute tile (75.1 MHz typical-corner extracted Fmax) and the full routed 16×16 macro-backed ASIC, including extracted timing,
GDS artifacts and the die-area experiment.

![Real routed Tiny NPU compute tile](docs/images/tiny-npu-tile4-layout.jpg)

## What is implemented today

Validated by CI/tests in `sim/verilator`:
- Numerical RTL MAC/array, microcode controller, SRAM/AXI DMA, signed GEMM, activation and vector engines
- Verilator regression binaries:
  - `test_mac_unit`
  - `test_systolic_array`
  - `test_npu_smoke`
  - `test_integration`
  - `test_gpt2_block` (legacy program-launch smoke test, not numerical GPT-2 validation)
  - `test_microcode_controller` (delayed instruction fetch response, actual byte stride, engine-idle gating, END/length/fault drain)
  - `test_npu_vector` (real microcode → vector ALU → SRAM, checked ADD/MUL/COPY outputs)
  - `test_npu_dma` (AXI load → vector COPY → AXI store, backpressure and response errors)
  - `test_npu_gemm` (signed tiled matrix multiplication through real SRAM and array RTL)
  - `test_npu_gelu` (fixed-point GELU through SRAM, including GEMM → GELU → DMA store)
  - `test_bounded_round_div` (exact ties-to-even saturated quotient, directed and randomized checks)
  - `test_npu_layernorm` (multi-row signed Q4 affine LayerNorm through SRAM0)
  - `test_npu_softmax` (causal/unmasked fixed-point softmax and GEMM → softmax → GEMM)
  - `test_npu_transformer` (complete synthetic single-head causal pre-norm block with DMA and independent numerical checks)
  - `test_npu_packed` (raw compiled multi-layer programs, independent tensor checks, on-chip token selection)
  - `test_npu_packed_wide` (same independent checks at configurable 128/256-bit memory width, all AXI lanes, burst throughput, faults and physical-word hazards)
  - `NPU_KV_Cache` (chained RTL-generated cache, exact output checks through 16 positions)
- Deterministic output harness (`make benchmark-deterministic`)

The transformer-block regression executes all arithmetic on RTL: DMA load, LayerNorm, Q/K/V, causal attention, output projection, residual, second LayerNorm, FFN/GELU/FFN, residual, DMA store. The independent golden checks all tensors and demonstrates future-token perturbation leaves earlier outputs unchanged. This is a synthetic fixed-point block, not trained GPT-2 inference.

### Memory-width experiments

`npu_top.WORD_BYTES` defaults to 8 (64-bit AXI/SRAM), preserving existing
interfaces. Set it to 16 or 32 for a wider memory path without changing
64 KiB capacity, byte addresses or the microcode encoding. For new
fixtures, `memory_word_bytes: 32` with `align_ddr: true` aligns compiler
allocations and load payloads to the physical word size. Use
`-DNPU_WIDE_BYTES=16` or `32` at CMake configure time to select the
wide packed regression. The 256-bit AXI interface needs a compatible
memory controller; it does not imply a 256-bit external DRAM pin bus.

### Compile a Q4 block program

```bash
python -m python.tests.generate_packed_fixture example_blocks
python -m python.tools.compile_block example_blocks/stack/spec.json packed_output
```

The spec contains `tokens`, `hidden`, `ffn`, flat row-major
`input_codes`, and a list of `blocks`. Each block contains signed
INT8 Q4 codes for `g1,b1,g2,b2,wq,wk,wv,wo,w1,w2` (optional
projection biases `bq,bk,bv,bo,bf1,bf2`). Supported shapes are 1–16
tokens, hidden width ≤64 divisible by optional `heads` (default 1),
head width 1/4/16/64, and positive FFN width subject
to SRAM and instruction limits. Output includes raw little-endian
`program.bin`, boot `sram.bin`, external `ddr.bin`, and
`layout.json` with the memory map. Golden fixtures validate chained blocks, biases, two independent heads and a two-layer hidden-width-2/head-width-1 shape without model downloads.
Install NumPy for the CMake-generated independent numerical fixture.
Optional per-matrix `weight_scales` maps matrix names to
`[multiplier, shift]` (positive uint8 multiplier, shift 0–62), so signed
INT8 matrix codes can use multiplier/2^shift instead of Q4. Input/output
activations remain Q4; the compiler emits that scale as the GEMM requant.
The existing defaults are unchanged.

### Run actual tiny GPT-2 checkpoint blocks locally

The pinned public [tiny-gpt2 checkpoint](https://huggingface.co/sshleifer/tiny-gpt2)
is supported by a local experiment. The Flax messagepack is read as numeric
arrays, with its SHA256 checked; normal CI uses synthetic fixtures only.
No checkpoint or generated weight images are included in this repository.

```bash
curl -fL https://huggingface.co/sshleifer/tiny-gpt2/resolve/5f91d94/flax_model.msgpack -o flax_model.msgpack
python -m pip install msgpack numpy
python -m python.tools.pack_tiny_gpt2_checkpoint flax_model.msgpack checkpoint_run --tokens 0 1 2
sim/verilator/build/test_npu_packed checkpoint_run
```

Optional `--residual-frac 10` or `--residual-frac 11` activates the
backward-compatible mixed precision path; Q4 remains the default.
LN consumes the selected residual format and outputs Q4, projections and
GELU use Q10, softmax logits stay Q4, and output/FFN contraction return
to residual format. Wider residual range Q10 versus finer Q11 is a
calibration decision; inputs must fit signed INT8.

This packs actual embeddings plus position embeddings, both layers'
matrix weights and affine parameters, uses symmetric per-matrix scales,
and executes the two-block pre-final-LayerNorm hidden-state path.
`checkpoint_report.json` reports matrix zero counts and FP64-vs-Q4
errors. **Precision finding:** default Q4 activations are too coarse for
this checkpoint's small residuals; some prompts collapse completely.
Mixed precision retains nonzero residual updates and substantially reduces
hidden-state error on the tested sequences. Matching the independent
quantized reference verifies hardware arithmetic, not general FP32 fidelity
or useful token generation. Optional `--logits` includes final LayerNorm for the last token and a
tiled vocabulary projection using the tied embedding matrix. The actual
RTL emits all 50,257 raw little-endian INT32 logit codes into DDR;
the test runner compares every code and writes `actual_logits.bin` only
on a successful match. The manifest records the common logit scale, and
the report compares quantized and FP64 reference argmax (ties use the
first token). For example:

```bash
python -m python.tools.pack_tiny_gpt2_checkpoint flax_model.msgpack checkpoint_logits --tokens 0 1 2 --residual-frac 11 --logits
sim/verilator/build/test_npu_packed checkpoint_logits
```

### Generate consecutive tokens on the RTL simulator

```bash
python -m python.tools.rtl_greedy_generate flax_model.msgpack sim/verilator/build/test_npu_packed generation_run --tokens 15496 995 0 --steps 3
```

This host loop uses the simulator's verified output bytes to select each
next token (first-index tie break), appends that ID, recompiles the entire
context and reruns RTL. It stops at EOS, requested count, or the 16-token
context limit rather than silently truncating. The output directory must
be new; per-step program images, RTL logs and verified actual logits are
saved locally along with `generation.json`. Each step compares against
the independent quantized and float references conditioned on the **same
RTL-selected prefix**. It is not a KV cache or an
optimized token-generation engine. For on-chip greedy selection, add
`--hardware` to the generation command. The fused GEMM reduction
returns exactly one little-endian uint32 token ID instead of all logits;
the runner verifies and saves `actual_token.bin`. The host still
recompiles the complete prefix at each step.

For deeper stacks, use `--reuse-workspace` with either checkpoint
packing or generation. This reuses layer scratch and retains only the
latest residual and final live tensors. Add `--compact-workspace` (requires `--reuse-workspace`) to share
matrix and per-attention-head scratch within each layer.
For debugging checkpoint packing,
`--audit-layers` additionally writes each layer's residual into guarded
DDR output storage, verified by the test runner.

The compiler accepts an optional aligned `ucode_base` to make room for
longer programs (generation defaults to 0xE000); it verifies data/program
non-overlap and capacity. Existing 0xF600 programs are unchanged.

Verified local example: token IDs [15496, 995, 0] (`Hello world!`)
produce three tokens [16046, 16046, 16046] on RTL (` stairs stairs stairs`).
All 50,257 raw logits match the independent quantized reference at each
step and each selected token matches the FP64 reference on that prefix.
The tiny checkpoint is a functional test, not evidence of useful language
quality or production performance.

### Research experiment: pretrained TinyStories GPT-2 (3M)

The optional local-only packer supports the pinned
[calum/tinystories-gpt2-3M](https://huggingface.co/calum/tinystories-gpt2-3M)
research-use checkpoint (8 layers, hidden 64, FFN 256, 16 attention heads,
50,257 vocabulary entries). Follow the model card's noncommercial
research-use terms. Model weights and generated memory images are not
part of this repository or CI.

Download the three pinned files locally. Use a recent trusted CPU
PyTorch (2.6 or later) and `tokenizers==0.21.4`, in addition to NumPy:

```bash
mkdir -p tinystories-local
base=https://huggingface.co/calum/tinystories-gpt2-3M/resolve/83fd442d0a11fc48b5260867454af209f80465c1
for file in pytorch_model.bin config.json tokenizer.json; do
    curl -fL "$base/$file" -o "tinystories-local/$file"
done
python -m python.tools.pack_tinystories_checkpoint tinystories-local tinystories-run --prompt "Once upon"
sim/verilator/build/test_npu_packed tinystories-run
```

The packer checks SHA-256 for all three files and loads tensors using
PyTorch's weights-only mode; no external model code is executed.
It uses the existing Q4 ISA, compact SRAM allocation, per-layer
DDR reference snapshots and on-chip greedy selection. The simulator
must compare every audited layer residual and the selected token to the
independent fixed-point reference. The report additionally compares with
a floating-point NumPy model; matching argmax is not FP32 equivalence.
`--tokens 7454 2402` gives the same two-token prompt; `--full-logits`
packs raw vocabulary scores instead. For this larger model, the
strided-head copy instruction allows up to eight prompt tokens.
The older 1D copies remain available with `--legacy-head-copies` (two
tokens maximum). To generate several tokens with the trained model's
actual on-chip choices, use the host autoregressive driver:

```bash
python -m python.tools.rtl_tinystories_generate tinystories-local sim/verilator/build/test_npu_packed story-generation --prompt "Once upon" --steps 3
```

Each step compiles and reruns the complete prefix, verifies all eight
layer snapshots, and feeds back the actual four-byte RTL token. It
stops at EOS, eight total context tokens, or the requested count.
Use `--kv-cache` for incremental decoding instead:

```bash
python -m python.tools.rtl_tinystories_generate tinystories-local sim/verilator/build/test_npu_packed story-cached --prompt "Once upon" --steps 12 --kv-cache
```

The first launch performs causal prefill (up to eight prompt tokens).
Each later launch computes only the newest token's projections and FFN,
appends the new K/V codes to each layer's prior cache, and evaluates a
single unmasked query over the cached history. Cache and layer snapshots
are checked against an independent full-prefix fixed-point reference;
only the actual exported RTL cache bytes and token feed the next launch.
This extends the total context to 16 tokens within the existing softmax
limit. The simulator reloads DDR and exports the complete cache on each
launch; direct append-only DDR residency, model-weight residency and
production-quality throughput remain future work.

Add `--prefetch-vocab` to the trained greedy generation command to use
two disjoint SRAM vocabulary buffers and overlap the next DDR load with
the current GEMM. The trained model uses 256-row tiles to keep both
buffers and the larger microcode program within 64 KiB. The flag enables
aligned DDR payload packing by default; use
`--no-align-ddr` for comparison, or `--align-ddr` without prefetch.
Prefetch is optional; ordinary programs retain serial dispatch. Hardware
checks word-level address hazards and falls back to serial execution when a
prefetch is unsafe. The driver requires measured overlap and the same
fixed-point verification before accepting a generated token.

## What is roadmap (not yet production-complete)

- Full end-to-end LLM inference fidelity/performance
- Complete microcode/engine feature parity with architecture spec
- FPGA timing/resource closure and hardware bring-up
- Expanded lint/warning cleanup across all RTL modules

See `docs/ARCHITECTURE.md` and roadmap issues for details.

## Quick Start

```bash
# Build simulation
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build -j$(nproc)

# Run all tests
ctest --test-dir sim/verilator/build --output-on-failure

# Deterministic baseline harness (defaults to RUNS=3)
make benchmark-deterministic

# Override repeat count (N runs + hash compare)
RUNS=5 make benchmark-deterministic
```

## CI

GitHub Actions runs three checks:
- `stable-regression`
- `full-ctest`
- `lint`

Branch protection hardening guide: `docs/CI_BRANCH_PROTECTION.md`

## Repository layout

```
tiny-npu/
├── rtl/                    # SystemVerilog RTL
├── sim/verilator/          # Verilator testbenches + CMake
├── python/                 # Model/data helper tooling
├── docs/                   # Architecture + process docs
├── benchmarks/             # Deterministic benchmark harness + baseline
└── .github/workflows/      # CI
```

## Minimal real-weights LLM demo (interactive + first-token compare)

This repository includes a minimal end-to-end path that uses **real HuggingFace GPT-2-family weights** (default: `sshleifer/tiny-gpt2`) and reports:
- **reference generation** from full HF model
- **simulated token** from an INT8 projection-only path (real hidden-state + real `lm_head`, first-token only)

### 1) Prepare artifacts in `demo_data`

```bash
python -m python.run_tiny_llm_sim --prepare --prompt "hello"
```

This runs export + quantization/packing. Pack assumptions are recorded in `demo_data/quant_manifest.json`.

### 2) One-shot run (JSON output)

```bash
python -m python.run_tiny_llm_sim \
  --prompt "Hello tiny NPU" \
  --max-new-tokens 16 \
  --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

Optional smoke check integration (if Verilator build exists):

```bash
python -m python.run_tiny_llm_sim --prompt "Hello tiny NPU" --run-verilator-smoke
```

### 3) Interactive mode

```bash
python -m python.run_tiny_llm_sim --interactive --max-new-tokens 16 --temperature 0.9 --top-k 40 --top-p 0.95 --seed 42
```

### 4) Smoke/regression check

```bash
python -m unittest python/tests/test_tiny_llm_smoke.py
```

> Note: this smoke test auto-skips when model dependencies/download are unavailable in the environment.

### 5) First-token evaluation harness (reference vs simulated)

```bash
python3 -m python.eval_first_token --prepare
# writes:
#   benchmarks/results/first_token_eval/first_token_eval.csv
#   benchmarks/results/first_token_eval/summary.json
```

This gives you a prompt-set match rate so improvements can be measured over time.

### 6) Prompt-set variation check (interactive quality)

```bash
python3 -m python.eval_prompt_variation
# writes:
#   benchmarks/results/prompt_variation/prompt_variation.csv
#   benchmarks/results/prompt_variation/summary.json
```

This reports unique first-token count and variation ratio across a prompt set.

### Current limitations

- The legacy projection-only demo described here is separate from the numerical RTL paths above.
- `simulated` remains first-token projection-only INT8 emulation, not full block-by-block RTL execution.
- The host-driven numerical RTL path above supports greedy generation and a functional K/V cache; persistent in-system DDR allocation and append-only cache updates remain future work.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR.

## License

MIT License - See [LICENSE](LICENSE)
