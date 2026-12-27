# 17.3% fewer Qwen2 cached decode cycles

The signed precision compiler previously serialized high/low weight-plane DMA
and four INT8 GEMV dot products per output tile. The new opt-in path uses the
existing word-disjoint DMA/GEMM issue logic: preload the low plane during the
second high-plane dot, and preload the next high plane during the second low-plane
dot. Each plane has a separate physical SRAM region. Arithmetic, quantization,
signed-wide score selection, DDR payload and outputs do not change.

No RTL or interface change is required. SRAM is repartitioned for known Qwen
shapes: 896-wide projections use up to 32 rows and microcode at 0xf000;
4864-wide projections use up to five rows and microcode at 0xe800. Other shapes
retain the serial path. A 1024-row vocabulary chunk uses the 896-wide layout
and the existing uint32/INT64 winner interface. The host runtime exposes the
opt-in flag `--prefetch`; older verified fixtures remain serial by default.

## Actual real-weight isolated comparisons (256-bit configuration)

| Projection | Memory service | Serial cycles | Prefetched cycles | Reduction |
|---|---|---:|---:|---:|
| Q (896 × 512) | Stalled | 180,847 | 148,491 | 17.9% |
| Q (896 × 512) | Continuous | 124,239 | 95,259 | 23.3% |
| FFN down (4864 × 192) | Stalled | 341,511 | 273,855 | 19.8% |
| FFN down (4864 × 192) | Continuous | 225,647 | 179,571 | 20.4% |
| Tied vocabulary (896 × 1024) | Stalled | 356,723 | 290,935 | 18.4% |

All outputs/winner records matched byte-for-byte; actual AXI read payloads were
identical (919,296 / 1,877,504 / 1,836,800 bytes respectively). The testbench
verified retained raw INT32 partial planes, final output, both weight slots,
guards, burst accounting and no unexpected overlap. These are isolated actual
numerical RTL kernels with FP64-prepared diagnostic inputs, not full-model
throughput. The narrow and wide synthetic projections also passed both
continuous and stalled memory models (16–23% fewer cycles), plus wide-score
negative/global-ID tie and uint32 boundary tests.

Reproduce with the pinned Qwen2 checkpoint:

```sh
python -m python.tools.benchmark_precision_prefetch qwen2-local sim/verilator/build/test_npu_packed_wide prefetch-bench
python -m python.tools.qwen_general generate qwen2-local benchmarks/results/qwen_calibration_v1.json optimized --prompt 'The sky is' --new-tokens 2 --simulator sim/verilator/build/test_npu_packed_wide --prefetch
```

[Real-weight report](../benchmarks/results/qwen_precision_prefetch_real.json)
· [Synthetic report](../benchmarks/results/qwen_precision_prefetch_synthetic.json)

## Actual cached block validation

All four causal positions of the held-out Sky prompt passed actual layer-zero
execution using the frozen calibration and actual prior K/V values. The supplied
oracle token sequence is fixed for this layer-only diagnostic; this is not
full-model generation. All four residual and cache hashes match the independent
integer reference. Each layer has 1,166,584 cycles of useful GEMM/DMA overlap;
total cycles were 5,039,524 / 5,190,750 / 5,194,782 / 5,197,806 for visible
contexts 1/2/3/4. [Evidence](../benchmarks/results/qwen_precision_prefetch_layer0.json).

The [optimized hosted workflow](../.github/workflows/qwen-general-prefetch.yml)
has completed the entire held-out prompt and exact comparison with prefetch on.

## Full checkpoint prefetch validation

Numerical RTL replay of the same 3-token held-out text prompt and two greedy
outputs, pinned Qwen2-0.5B, frozen calibration and 256-bit stalled AXI.
Both complete runs verified all 96 layer residual/cache pairs and the two
full-vocabulary winners against the independent integer contract; the
residuals, cache bytes, winner IDs/signed scores and AXI read/write payloads
are identical between runs.

| Causal position | Serial cycles | Prefetched cycles | Reduction | AXI read bytes (both) |
|---|---:|---:|---:|---:|
| 0 (prefill) | 146,128,211 | 120,760,115 | 17.4% | 718,878,208 |
| 1 (prefill) | 149,757,635 | 124,389,539 | 16.9% | 719,390,848 |
| 2 (prefill + vocabulary) | 202,896,425 | 167,767,697 | 17.3% | 992,018,112 |
| 3 (cached decode + vocabulary) | 202,969,001 | 167,840,273 | 17.3% | 992,105,472 |
| Total | 701,751,272 | 580,757,624 | **17.2%** | 3,422,392,640 |

The cached decode step requires **17.3% fewer cycles**, or **1.209×**
equal-clock throughput. The vocabulary step alone moves from 53,042,022
to 43,281,390 cycles at each generation position. Total AXI write payload
is 4,902,712 bytes in both runs; measured useful GEMM/DMA overlap is
132,611,546 cycles across the full optimized replay. This is not wall-clock
simulation acceleration, a new physical Fmax, or a silicon tok/s measurement.

- Serial: [hosted actual run 52066171702](https://github.com/hulohot/tiny-npu/actions/runs/52066171702), source `7f2e47cbd6c4b43ca1609700ea15f9fddc18c326`;
  [artifact 17965677580](https://github.com/hulohot/tiny-npu/actions/runs/52066171702/artifacts/17965677580),
  archive SHA256 `ed415de50dc09d02bd9b68b2758184b848c89916a59286d1677aa6d06e80d952`.
- Prefetch: [hosted actual run 52084999399](https://github.com/hulohot/tiny-npu/actions/runs/52084999399), source `14054d00224253108ad7eb83ec3794b258dcdff8`;
  [artifact 17976394308](https://github.com/hulohot/tiny-npu/actions/runs/52084999399/artifacts/17976394308),
  archive SHA256 `baec1a1003b7e13816b7fd2736e8501d22bc8208b8d9ea609a33acd3b0db5ed6`.

[Machine-readable result](../benchmarks/results/qwen_general_prefetch_full.json)
retains all 96 common layer/cache hashes, both runs' per-layer cycles and
traffic, the actual vocabulary score records, equal-clock comparison and
source provenance. The hosted full logs/outputs have finite artifact retention.

## System implications

Overlap hides part of the memory service time without reducing its payload.
The 256-bit interface at the older 38.9 MHz GPT-2 post-route clock offers
about 1.24 GB/s at an ideal one beat/cycle; Qwen2 INT12 stored in two byte planes
requires about 988 MB of weight traffic/token before cache, protocol and compute.
Even the ideal raw weight bandwidth would bound this architecture near 1.3
tokens/s if clock and streaming assumptions held. This is a bandwidth-budget
illustration, **not** a measured Qwen clock or speed. Reaching materially higher
throughput requires much lower bits/weight, more sustained memory channels,
native wide/packed dot products and a fresh physical architecture/STA budget.
