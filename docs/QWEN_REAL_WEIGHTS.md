# Official Qwen2-0.5B real-weight projection experiment

This verifies the actual layer-0 projections and full decoder block at
position zero, **not end-to-end Qwen2 generation**. The checkpoint is the public Apache-2.0
[Qwen/Qwen2-0.5B](https://huggingface.co/Qwen/Qwen2-0.5B),
revision `91d2aff3f957f99e4c74c962f2f408dcc88a18d8`. The model has
494,032,768 BF16 parameters, hidden 896, 14 query heads of width 64,
2 K/V heads, FFN 4864, 24 layers and 151,936 vocabulary entries.

## Method

The numerical RTL loads the actual token embedding (token 151643) and
first-layer RMS gamma, executes full-width RMSNorm, streams signed INT8
weight tiles, accumulates over all 896 input columns, requantizes, and
adds the actual quantized Q, K and V biases. All values and DMA ordering
are verified against independent integer reference. No intermediate
activation or dot product is computed by the host and fed to RTL.

The unscaled BF16 embedding is small (RMS 0.01934). For this isolated
experiment it is multiplied by 64 before Q4 coding (874/896 nonzero
codes, no input saturation); RMS approximately cancels a positive change
in scale. Literal Q4 Q/K biases would clip 100/896 and 57/128 values,
respectively. Instead the Q/K output codes use fractional width −1 (2
units/code) and V uses +8, with corresponding power-of-two adjustment to
the existing GEMM requant scale and bias codes. These are explicit
comparison scales, not a complete mixed-precision scheme. There are zero
clipped input, gamma, bias or output codes in the verified runs.

| Actual layer-0 projection | Shape [out,in] | Simulated cycles, 256-bit | Read payload | FP64 cosine |
|---|---:|---:|---:|---:|
| Q | 896 × 896 | 418,951 | 805,504 B | 0.99605 |
| K | 128 × 896 | 76,947 | 116,608 B | 0.99964 |
| V | 128 × 896 | 76,947 | 116,608 B | 0.97345 |

All three full projections use the two-pass RTL RMS, actual streamed
DDR weights, and exact integer golden. FP64 cosine similarity and error
measure quantization approximation, not bit-exact floating-point
equivalence. See [Qwen-shaped numerical substrate](QWEN.md) and
[machine-readable real-weight evidence](../benchmarks/results/qwen_projection.json).

## Reproduce

```sh
mkdir -p qwen2-local
base=https://huggingface.co/Qwen/Qwen2-0.5B/resolve/91d2aff3f957f99e4c74c962f2f408dcc88a18d8
for file in config.json model.safetensors; do
    curl -fL "$base/$file" -o "qwen2-local/$file"
done
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build --target test_npu_packed_wide
python -m python.tools.verify_qwen_projection qwen2-local sim/verilator/build/test_npu_packed_wide qwen-projections
```

The script validates both file digests and numeric tensor storage; no
third-party model code is executed. Weights are not tracked. The exact
RTL source is wide RMS revision `741e8164fead35ba560487991f03feb966f660b5`
and tiled projection compiler revision `3d7f2df6f65788a5aea461c6856f890c6de55e86`.

A complete model still needs nonzero-position RoPE and attention,
multi-layer off-chip orchestration, tiled vocabulary selection and
persistent cache, all independently verified. The weight
payload for this 494M-parameter model is roughly 494 MB/token at INT8 if
fully streamed; 100 tok/s would require approximately 49.4 GB/s before
overhead. The old TinyStories physical Fmax and rate do not apply.


## Full real decoder block at position zero

The same pinned model's first decoder layer runs in one microcode
program, with no data-dependent host intermediates. It performs both
wide RMS normalizations, complete Q/K/V, all 14 grouped-query dot
products and one-key softmax/context, attention projection and
residual, gate/up, SiLU and product, down projection and final
residual. Position-zero rotary rotation is identity; the score scale
does not change one-key softmax.

The single input was calibrated using residual fractional width 7,
Q/K −1, V/context 8, and gate/up/gated 4; the GEMM scales convert each
edge to its chosen representation. This input-specific calibration
is not a production quantization policy. The actual final residual
has FP64 cosine 0.98014, MAE 0.02630, one saturated code and 875/896
nonzero codes. All codes match the independent fixed-point golden.

| Verified measurement | Result |
|---|---:|
| Raw microcode instructions / bytes | 1,113 / 17,808 |
| SRAM workspace bytes | 44,288 |
| Independent DDR audits / retained SRAM regions | 18 / 12 |
| Simulated cycles (256-bit stalled AXI) | 9,268,995 |
| DDR read / write payload including audits | 14,913,280 / 28,060 B |
| GEMM cycles | 7,740,172 (83.5%) |
| Actual residual bytes | 896 |

The successfully verified generic output is exported only after
numerical, guard, DMA and profiling checks; bytes are available to a
subsequent launch. Actual residual SHA256
`6b3d3b71eb24c589fab698b9a8cb8564b6c75d2c7793e8474de24194691fd405`.
The simulated output and report are not physical timing or throughput.

```sh
python -m python.tools.verify_qwen_block qwen2-local sim/verilator/build/test_npu_packed_wide qwen-block
```

[Actual first-block report](../benchmarks/results/qwen_block.json) contains
all stage metrics, checkpoint and actual output/log digests. The
numerical RTL/compiler source is `6ba45b93e798a836b9d0d8bf96532807d5b33376`.
The next steps are verified per-layer residual handoff for all 24
layers, tiled 151,936-entry vocabulary and actual token selection, then
nonzero-position RoPE and GQA cache decoding.

## Scalable vocabulary and staged residual handoff

Two consecutive actual blocks (layers 0 and 1) have been executed
using the verified residual from layer 0 as layer 1's input, reformatted
with explicit integer ties-to-even storage conversion. Both layers
passed their 18 independent DDR audits, at 9,268,995 simulated cycles
each on the original path; global FP64 residual cosines 0.9801 and
0.9306, respectively. This is not yet a 24-layer token.

The extended vocabulary chunk mode returns a 32-bit global token ID
and signed 32-bit winning score in actual RTL. A real-weight isolated
33-row interval [131060, 131093) using the layer-0 residual and final RMS
gamma returned global token 131072, signed score 21904, exactly
matching the independent fixed-point argmax across the 17-bit boundary.
The same output bytes pass the original and optimized paths (34,303
versus 20,359 cycles). It is a diagnostic subset, not a complete token
selection; the reference FP64 winner for this subset differs.

The same complete actual first-block fixture was rerun on the bounded
wide-K chunked GEMV RTL: **9,268,995 → 2,071,595 cycles (77.7% fewer)**,
all 18 intermediate audits, 12 retained SRAM tensors and final residual
byte-identical. GEMM cycles fell from 7,740,172 to 543,400 (93.0% fewer).
Both runs read exactly 14,913,280 bytes; the optimized path is now
dominated by DDR service rather than the old repeated operand loads.
No new physical Fmax is asserted.

[Machine-readable progress evidence](../benchmarks/results/qwen_wide_progress.json)
includes the exact real residual and winner hashes, cycles, traffic,
and calibrated two-layer handoff. Full position-zero driver:

```sh
python -m python.tools.rtl_qwen_pos0 qwen2-local sim/verilator/build/test_npu_packed_wide qwen-pos0 --layers 24 --calibration p99 --vocab
```

The full run is a functional fixed-point experiment; the current INT8
calibration is not sufficient for reliable Qwen2 fidelity. See
[precision feasibility](QWEN_PRECISION.md). The separate driver can
resume from completed audited layer and vocabulary reports; it never
uses the FP64 activation as the actual next layer input.
