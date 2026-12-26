# Official Qwen2-0.5B real-weight projection experiment

This is an isolated layer-0 arithmetic test, **not end-to-end Qwen2
generation**. The checkpoint is the public Apache-2.0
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

A complete decoder needs full-width attention/RoPE, gated FFN, residual
scale management, multi-layer off-chip orchestration, tiled vocabulary
selection and persistent cache, all independently verified. The weight
payload for this 494M-parameter model is roughly 494 MB/token at INT8 if
fully streamed; 100 tok/s would require approximately 49.4 GB/s before
overhead. The old TinyStories physical Fmax and rate do not apply.
