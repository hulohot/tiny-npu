# Tiny NPU

SystemVerilog accelerator for quantized transformer inference, from numerical RTL simulation to physical implementation. The design uses a programmable microcode engine, a tiled MAC array, vector processing and off-chip weight streaming.

**Current baseline:** trained GPT-2 and a 4.62M Llama-style checkpoint with verified KV-cached RTL decode. Official Qwen2-0.5B has verified [two-position autoregressive RTL inference](docs/QWEN_CACHED.md#full-checkpoint-cached-validation); general prompt and context support remain development targets.

## Results

| Metric | Verified baseline |
|---|---:|
| Stalled AXI cycles/token | 9,908,916 → 582,303 (**94.1% reduction**) |
| Continuous eligible AXI cycles/token | 358,347 |
| SKY130 typical-corner extracted Fmax | 38.87 MHz |
| Projected decode throughput | 108.5 tok/s |
| Full-core die | 7.2 × 5.0 mm |
| Router markers; setup / hold violations | 0; 0 / 0 (27.5 ns) |

Benchmark: pinned TinyStories GPT-2 3M, 15-position cached decode, 256-bit memory path. All eight layer outputs, all sixteen K/V tensors and the selected token match the independent fixed-point reference. Throughput is a projection from RTL cycle counts and post-route STA, assuming sustained DDR service (≥363 MB/s payload at 100 tok/s). It is not measured silicon performance. Foundry DRC/LVS, antenna closure, multicorner timing, power/IR and board validation remain open.

[Benchmark methodology and history](docs/THROUGHPUT.md) · [Physical design and GDS artifacts](docs/ASIC.md)

The trained [Llama-style experiment](docs/LLAMA.md) generated six verified tokens from "Once upon"; its cached context-8 replay used 304,039 continuous-read RTL cycles. No Llama physical clock or silicon rate is established. Qwen2-0.5B: two consecutive RTL-selected tokens match FP64; all 48 layer residuals and K/V pairs match the independent integer contract. Position-zero and cached position-one replay use 199.17M and 202.86M simulated cycles respectively. No physical throughput or general-prompt claim. [Numerical evidence](benchmarks/results/qwen_cached_full.json).

## Architecture

```text
Host / microcode compiler
          │
AXI4 ── DMA ── 64 KiB SRAM ── 16 × 16 INT8 MAC array / GEMV
                 │
                 └─────────── Vector, LN/RMSNorm, GELU/SiLU, softmax
                                     │
                              Greedy token selection
```

- Configurable 64/128/256-bit AXI and SRAM datapaths, with DDR/GEMM overlap.
- 256 MACs; up to 32 signed GEMV lanes. 32 physical SRAM macros in the SKY130 implementation.
- Fixed-point causal attention, quantized projections, residual updates and on-chip greedy selection.
- Host-managed incremental K/V cache; prefill up to 8 tokens, total context up to 16.
- 44 regression tests cover numerical arithmetic, packed programs, DMA, cache and wide-memory behavior.

The end-to-end GPT-2/Llama compiler supports hidden dimensions up to 64; tiled Qwen2 primitives support hidden width 896 and FFN width 4864. The trained model uses external weights; the full parameter set does not fit in on-chip SRAM. See [architecture specification](docs/ARCHITECTURE.md).

## Roadmap

| Milestone | Exit criteria | Status |
|---|---|---|
| GPT-2 baseline | Trained cached decode, bit-exact golden comparisons, routed physical baseline | Complete |
| Llama-style datapath | RMSNorm, RoPE, SwiGLU and grouped-query attention; numerical RTL block regression | Complete |
| Trained Llama-style model | Pinned 4.62M checkpoint, prefill and six cached tokens; numerical fidelity reported | Complete |
| Qwen2 position zero | Real 0.5B checkpoint, all 24 layers and full vocabulary | Complete |
| Qwen2 two-position cached decode | Higher-precision RoPE, causal attention, actual K/V reuse, two RTL-selected tokens matching FP64 | Complete |
| Qwen2 general inference | Prompt prefill, longer context, deployable calibration and memory optimization | Planned |
| Hardware signoff | Antenna/DRC/LVS, multicorner STA, power integrity and DDR integration | Planned |

Each milestone requires reproducible tests and measured cycles before any performance claim. See the [engineering plan](docs/ROADMAP.md) for dependencies and acceptance gates.

## Run

Requires CMake, Verilator, a C++ compiler, Python 3 and NumPy.

```sh
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build -j$(nproc)
ctest --test-dir sim/verilator/build --output-on-failure
```

For trained-checkpoint inference, packing examples, and the deterministic benchmark, see [usage](docs/USAGE.md). Model weights and generated memory images are not tracked.

## Repository

| Path | Purpose |
|---|---|
| `rtl/` | Synthesizable engines and top-level integration |
| `sim/verilator/` | Numerical regressions and execution harness |
| `python/` | Checkpoint packing, microcode generation, fixed-point references |
| `scripts/asic/` | Pinned OpenROAD flow and physical checks |
| `docs/` | Architecture, roadmap, benchmarks and verification evidence |

[Engineering progress](docs/PROGRESS.md) · [FPGA feasibility](docs/FPGA.md) · [Contributing](CONTRIBUTING.md)

[MIT license](LICENSE).
