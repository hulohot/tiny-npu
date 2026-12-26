# Real Qwen higher-precision projection

The existing INT8 MAC array computes four signed-byte dot products
(HH/HL/LH/LL); the new numerical RTL combine stage reconstructs the
exact signed wide sum and optionally requantizes to INT16 on chip.
No host partial sums feed the output. This is an isolated real-weight
projection, not a complete higher-precision decoder.

The pinned official Qwen2-0.5B model has a large residual outlier and a
sensitive cancellation at layer 22. For a calibrated position-zero
input, this diagnostic takes the FP64 layer-22 gated vector as a
host-prepared isolated kernel input, quantizes it to balanced signed
16-bit codes (fractional width 4), and uses the actual layer22 down
projection weights quantized to 12 bits with a shared matrix scale.
It selects output rows 0..15 and the outlier row 570. Each dot has
4,864 terms. Raw wide accumulation and signed INT16 requant both pass
exact independent numerical checks including all four partial planes,
SRAM guards and DMA ordering.

| Result | Actual numerical RTL |
|---|---:|
| Raw INT64 output | 304,291 simulated cycles |
| INT16 requantized output | 303,999 simulated cycles |
| Read bytes per launch | 175,104 |
| Requantized FP64 cosine | 0.99999985 |
| Requantized FP64 MAE | 0.12464 |
| FP64 outlier magnitude | −1059.323 |

The weight and activation scale are calibrated for this one diagnostic,
not a full-model fixed-point plan. FP64 similarity is distinct from
actual exact integer verification. No physical Fmax or useful Qwen2
full-model fidelity is claimed. See [machine-readable evidence](../benchmarks/results/qwen_precision_projection.json).
The actual numerical RTL revision is
`a8727796d5b9fab6a41f8674aad16c4d9dbc252b`.

```sh
python -m python.tools.verify_qwen_precision_projection qwen2-local sim/verilator/build/test_npu_packed_wide qwen-precision-real
```

INT16 RMSNorm with explicit binary points has separately passed real
checkpoint verification (see below). Remaining arithmetic includes
residual and gated activation precision, then actual multi-layer
checkpoint propagation and cache. The current per-token model policy
is not yet safe from outlier-related accuracy loss.


## Real Qwen2 normalization with a large activation outlier

The same official checkpoint at layer 22, position zero, was used to
test the new signed INT16 two-pass RMSNorm. This independently calibrated
kernel input is prepared by the FP64 reference, not by prior RTL layers.
The input has 896 elements and a maximum magnitude of 1053.205. Binary
points are input 4, gamma 12 and output 9, with epsilon 2^-20.

| Result | Numerical RTL |
|---|---:|
| Cycles (256-bit stalled AXI) | 113,275 |
| FP64 cosine | 0.99999971 |
| FP64 mean absolute error | 0.00071263 |
| FP64 max absolute error | 0.00376297 |

Actual output, retained input/gamma, guards and DMA checks match the
independent integer reference exactly. [Machine-readable evidence](../benchmarks/results/qwen_precision_rmsnorm.json).
No clock or physical area is established for these new engines.

```sh
python -m python.tools.verify_qwen_precision_rmsnorm qwen2-local sim/verilator/build/test_npu_packed_wide qwen-rms-real
```
