# Engineering roadmap

The objective is a reproducible numerical transformer accelerator, with architecture support, measured simulation throughput and physical evidence reported separately. The GPT-2 baseline is fixed at the merged 256-bit implementation; changes must preserve its numerical results and regression coverage.

## Milestones and acceptance gates

| Phase | Work | Acceptance gate |
|---|---|---|
| 0 — Baseline | GPT-2, host-managed K/V cache, 256-bit streaming memory, SKY130 place and route | Complete: 25 tests; exact trained TinyStories output/cache; 94.1% fewer stalled cycles; 108.5 tok/s projected; zero router markers at timing-passing candidate |
| 1 — Llama-style block | RMSNorm; rotary position embeddings (RoPE); SiLU-gated FFN (SwiGLU); independent query and K/V head counts | Complete: unit and synthetic block/GQA/RoPE/cached decode RTL tests against independent goldens; GPT-2 regression unchanged |
| 2 — Trained Llama-style decode | Pinned small checkpoint; weight/tokenizer packer; multi-layer prefill and cache append; vocabulary projection | Complete: Maykeye/TinyLLama-v0, six actual RTL-selected tokens, all layer/cache checks, FP64 argmax matched and cycle evidence in [LLAMA](LLAMA.md) |
| 3a — Qwen2 position zero | Official 0.5B checkpoint; wide RMSNorm, tiled projections and signed-16 precision | Complete: 24/24 actual residual hashes; full 151,936-row wide token selection agrees with FP64 top token; [evidence](QWEN_PRECISION_PROJECTION.md#full-checkpoint-position-zero-validation) |
| 3b — Qwen2 cached decode | Nonzero-position higher-precision RoPE, multi-key GQA/causal attention and K/V cache reuse | Complete for two calibrated causal positions: 48 residuals and K/V pairs exact; both actual full-vocabulary tokens match FP64; [evidence](QWEN_CACHED.md#full-checkpoint-cached-validation) |
| 3c — Qwen2 general inference | Arbitrary prompt prefill, longer context, production calibration, memory bandwidth and performance | Multi-token prompts and decode across a representative quality suite; exact reference cache comparisons; quantified traffic, cycles and quality; architecture/physical targets separately established |
| 4 — Hardware closure | Antenna, foundry DRC/LVS, multicorner STA, EM/IR/power, compatible DDR interface and physical bandwidth | Signoff evidence on an exact source/layout revision, measured hardware inference and matching software inference |

Phases 1 and 2 completed with synthetic small shapes and the pinned trained 4.62M Llama checkpoint. Large checkpoint support is a separate compiler, memory and quantization problem. Official Qwen2-0.5B has 896 hidden dimensions, 14 query heads, 2 K/V heads, 4864 FFN width, 24 layers and 151,936 vocabulary entries; its 494M parameters imply approximately 494 MB/token if streamed at INT8, before overhead. A 100 tok/s target would need roughly 49.4 GB/s of weight payload alone. Phases 3a and 3b are numerically verified for two consecutive calibrated causal positions (199.17M and 202.86M simulated cycles), with actual token and K/V reuse. Phase 3c includes a [frozen-calibration prompt runtime](QWEN_GENERAL.md) with held-out software baseline and hosted RTL verification; it requires measured quality and a new memory/runtime budget. This is not a throughput claim. The throughput baseline is TinyStories GPT-2 3M only; it does not extrapolate to Llama/Qwen2. For the existing 100 tok/s target, 363 MB/s sustained read payload is required; larger models need a fresh bandwidth budget.

## Design and verification policy

- Keep existing opcodes and formats backward-compatible; introduce new modes only with explicit compiler/tests.
- Separate synthetic unit/block tests, trained-checkpoint numerical tests, simulation cycle measurements and physical STA.
- Compare independent fixed-point outputs at each layer and every cache update; report floating-point disagreement separately.
- Track area, memory footprint, traffic and cycles for each milestone before selecting a physical configuration.
- Keep all standard CI gates green; preserve exact immutable checkpoint/source provenance and report outstanding signoff checks.

## Historical maintenance queue

The following earlier reliability issue queue is retained for context. It is not the current architecture roadmap; verify issue status before reopening work.

## P0 (next)
1. #4 RTL warnings: eliminate remaining WIDTHTRUNC/WIDTHEXPAND in gemm_engine
2. #10 Verification: add dedicated unit tests for softmax/layernorm/gelu/vec engines

## P1 (high)
3. #2 CI: add scheduled nightly full regression + artifact retention
4. #3 CI: pin third-party action versions to immutable SHAs
5. #5 RTL warnings: complete case/default coverage in all FSM modules
6. #6 RTL hygiene: resolve multi-driver and dead-signal warnings in top-level wiring
7. #7 Benchmarking: add repeatability check target (N runs + hash compare)
8. #9 Docs: split ARCHITECTURE into Implemented vs Target sections by module
9. #13 Roadmap: milestone plan for warning debt burn-down (P0/P1/P2)

## P2 (medium)
10. #8 Benchmarking: publish per-test runtime/cycle baseline table
11. #11 Tooling: add `make lint-verilator` target with warning summary report
12. #12 Process: add PR checklist for CI checks, deterministic baseline, and docs updates

## Milestone #15 progress snapshot (2026-02-26, refreshed)

Milestone issue: #15 (RTL reliability + verification depth)

- ✅ Core prerequisites completed: #4, #6, #10
- ✅ Follow-up hardening completed: #2, #3, #5, #7, #11, #25
- ✅ CI gates active and green on main (`stable-regression`, `full-ctest`, `lint`)

At this point, milestone #15 criteria are satisfied and the issue can be closed after this roadmap update is merged.

## Working agreement
- Keep PRs scoped (1–3 related issues each).
- Keep `stable-regression`, `full-ctest`, and `lint` green before merge.
- Update benchmark baseline docs when outputs legitimately change.
