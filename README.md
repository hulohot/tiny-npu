# Tiny NPU

SystemVerilog accelerator for quantized transformer inference, from numerical RTL simulation to physical implementation. The design uses a programmable microcode engine, a tiled MAC array, vector processing and off-chip weight streaming.

**Current baseline:** trained GPT-2 and a 4.62M Llama-style checkpoint with verified KV-cached RTL decode. Official Qwen2-0.5B has verified [text-prompt prefill and two-token autoregressive RTL inference](docs/QWEN_GENERAL.md#actual-held-out-rtl-validation) with frozen offline calibration.

## Results

| Metric | Verified GPT-2 baseline (historical RTL) |
|---|---:|
| Stalled AXI cycles/token | 9,908,916 → 582,303 (**94.1% reduction**) |
| Continuous eligible AXI cycles/token | 358,347 |
| SKY130 typical-corner extracted Fmax | 38.87 MHz |
| Projected decode throughput | 108.5 tok/s |
| Full-core die | 7.2 × 5.0 mm |
| Router markers; setup / hold violations | 0; 0 / 0 (27.5 ns) |

Benchmark: pinned TinyStories GPT-2 3M, 15-position cached decode, 256-bit memory path. All eight layer outputs, all sixteen K/V tensors and the selected token match the independent fixed-point reference. Throughput is a projection from RTL cycle counts and post-route STA, assuming sustained DDR service (≥363 MB/s payload at 100 tok/s). It is not measured silicon performance. Foundry DRC/LVS, antenna closure, multicorner timing, power/IR and board validation remain open.

[Benchmark methodology and history](docs/THROUGHPUT.md) · [Physical design and GDS artifacts](docs/ASIC.md)

The trained [Llama-style experiment](docs/LLAMA.md) generated six verified tokens from "Once upon"; its cached context-8 replay used 304,039 continuous-read RTL cycles. No Llama physical clock or silicon rate is established.

**Qwen2-0.5B: 17.3% fewer cached decode cycles** (202.97M → 167.84M, 20.9% equal-clock throughput gain). Actual three-token text prompt plus two greedy outputs: all 96 residual/K/V pairs and both full-vocabulary winners match the independent integer reference with and without prefetch. AXI payload is unchanged (992 MB at the cached decode position). FP64 ranks are 2 and 1; quality, longer context and physical throughput remain open. [Benchmark](docs/QWEN_PREFETCH.md#full-checkpoint-prefetch-validation). The [precision study](docs/QWEN_QUANTIZATION.md) isolates weight and activation error: W12 weights alone match 14/14 FP64 choices, whereas the frozen INT16 path matches 11/14; global W4 is not viable on this diagnostic suite. [Optional lossless W12 packing](docs/PACKED_W12.md) achieves **24.9% fewer AXI read bytes** (992 → 745 MB/cached token), with all 96 layer/cache pairs and both full-vocabulary winners exact. Serialized unpacking adds 12.3% cycles versus serial and 35.8% versus prefetched execution. The [updated full core](docs/PACKED_W12.md#expanded-core-physical-feasibility) routed on an 8.4 × 6.2 mm die with zero router DRC markers and 28% utilization; extracted STA at 27.5 ns has 50 setup violations, zero hold. Physical timing, antenna and foundry signoff remain open. No new throughput projection.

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
- Host-managed incremental K/V cache; GPT-2/Llama prefill up to 8 and context up to 16; Qwen2 harness supports up to 64 visible positions (4 verified end to end).
- 48 regression tests cover numerical arithmetic, packed programs, DMA, cache and wide-memory behavior.

The end-to-end GPT-2/Llama compiler supports hidden dimensions up to 64; tiled Qwen2 primitives support hidden width 896 and FFN width 4864. The trained model uses external weights; the full parameter set does not fit in on-chip SRAM. See [architecture specification](docs/ARCHITECTURE.md).

## Roadmap

| Milestone | Exit criteria | Status |
|---|---|---|
| GPT-2 baseline | Trained cached decode, bit-exact golden comparisons, routed physical baseline | Complete |
| Llama-style datapath | RMSNorm, RoPE, SwiGLU and grouped-query attention; numerical RTL block regression | Complete |
| Trained Llama-style model | Pinned 4.62M checkpoint, prefill and six cached tokens; numerical fidelity reported | Complete |
| Qwen2 position zero | Real 0.5B checkpoint, all 24 layers and full vocabulary | Complete |
| Qwen2 two-position cached decode | Higher-precision RoPE, causal attention, actual K/V reuse, two RTL-selected tokens matching FP64 | Complete |
| Qwen2 text-prompt inference | Frozen calibration, 3-token prefill and two greedy outputs; exact RTL cache/residual comparisons | Complete for held-out fixture |
| Qwen2 weight prefetch | Exact full-checkpoint comparison and measured cycle reduction | Complete: 17.3% fewer decode cycles |
| Qwen2 lossless W12 packing | Full held-out replay with exact outputs and measured traffic | Complete: 24.9% fewer read bytes |
| Qwen2 deployment | Longer context, representative quality suite, inline unpack/prefetch and bandwidth architecture | Planned |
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
