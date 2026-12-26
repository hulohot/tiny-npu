# Qwen2 precision feasibility

The numerical RTL already verifies the real first decoder block, staged
two-layer residual handoff and isolated vocabulary selection. Full-model
execution and fidelity are different milestones.

For the actual official Qwen2-0.5B position-zero input (token 151643),
the independent FP64 model has large residual outliers: layer 2 reaches
620.0, later layers reach approximately 1070, and layer 22 largely cancels
that outlier. Layer 2's SwiGLU product reaches 1864.2. Simple INT8/Q4
residual storage cannot represent both the outlier and smaller values.

## Software-only precision study

Use the same pinned checkpoint and one input token. These results are
**not RTL measurements or a model-wide accuracy benchmark**.
The FP64 reference's next-token argmax is ID 32.

| Software numerical policy | FP64 rank of selected token | Logit cosine |
|---|---:|---:|
| Current Q4 max-based residual scaling | 79,299 | -0.102 |
| Q4 99th-percentile residual scaling | 6,369 | 0.499 |
| Q4 99.9th-percentile residual scaling | 993 | 0.091 |
| FP activations, per-tensor INT8 weights | 588 | 0.437 |
| FP activations, per-row INT8 weights | 4 | 0.969 |
| FP activations, per-row groups of 64 INT8 weights | 4 | 0.982 |
| FP activations, per-tensor INT16 weights | 1 | 0.99999 |
| Prototype residual16/activation16/weight12 | 1 | 0.970 |
| Prototype residual16/activation12/weight16 | 1 | 0.963 |
| Prototype residual16/activation16/weight16 | 2 | 0.975 |

The prototypes use floating-point RMS/SiLU on quantized values, integer
matrix products and explicit power-of-two calibration on this one input.
They are sensitivity studies, not claims of passing RTL. A matching
argmax on one input does not establish general model quality.

```sh
OPENBLAS_NUM_THREADS=1 python -m python.tools.analyze_qwen_precision qwen2-local precision.json
```

[Machine-readable report](../benchmarks/results/qwen_precision_analysis.json)
includes all 24 layer ranges, per-layer comparison and final logits
metrics. Quantization fidelity is a concrete engineering constraint:
a functional fixed-point pipeline may match its own numerical golden
but still generate a different token from the floating-point checkpoint.

## Engineering gate

The staged position-zero runtime must first produce actual verified
residual bytes for each layer and use those bytes as the next input;
the host only reformats storage and globally selects from real RTL
chunk maxima. Then add an exact higher-precision projection substrate
(complete-K accumulation, no host partial sums) and wider residual and
activation formats with audited scale conversion. Re-evaluate actual
trained logits against the FP64 reference on multiple prompts before
claiming useful Qwen2 inference or nonzero-position cached generation.

Neither the GPT-2 routed clock nor its 108.5 tok/s projection applies
to Qwen2. At 100 tok/s, fully streamed INT8 weights alone imply roughly
49.4 GB/s; packed INT4 roughly 24.7 GB/s, before traffic and protocol
overhead. Higher-precision paths require a fresh bandwidth assessment.
