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

## Composed high-precision decoder and raw GEMV acceleration

The signed-16 vector engine adds residual, multiplication and fused SwiGLU
with an integer piecewise-linear sigmoid approximation. An isolated real
layer-22 gate/up vector (4,864 values; product magnitude up to 1,933.85)
matched the exact hardware contract, with FP64 cosine 0.99999938 in 71,415
cycles. [Evidence](../benchmarks/results/qwen_precision_swiglu.json).

The raw INT32 GEMV path now reuses the bounded activation cache and row
partial sums before draining four little-endian bytes per output. On the
same synthetic four-plane precision projection fixture, K896/N9 raw
INT64 output fell from 52,199 to 4,847 cycles (90.7% fewer) and
K4864/N7 INT16 output fell from 269,671 to 16,079 (94.0% fewer).
The results and all four partial planes remain bit-identical. These
are simulated cycles, not physical Fmax or a chip measurement.

### Real first decoder block

All 40 kernel launches of official Qwen2-0.5B layer 0 at position zero
passed numerical RTL checks with shared matrix INT12 weights, INT16
activations/residuals, and explicit per-edge binary points. Each actual
kernel output feeds the next; the host packs/concatenates output tiles
and replicates the one visible GQA value. No FP64 activations feed the
runtime. At position zero the sole attention probability is exactly
one, so this is not nonzero-position or cached attention verification.

| Metric | Q4/INT8 prior experiment | Signed-16/INT12 |
|---|---:|---:|
| Residual FP64 cosine | 0.98014 | 0.99999072 |
| Residual FP64 MAE | 0.02630 | 0.00057955 |
| Stalled simulated cycles | 2,071,595 | 6,096,528 |

Higher precision currently costs about 2.94× more cycles but reduces
the residual MAE by about 45×, with a different calibrated format and
separate launch overhead. Each raw output, retained intermediate,
transfer and guard passed independently. The entire residual also
matches the separate exact-integer software contract byte-for-byte.
[Block evidence](../benchmarks/results/qwen_precision_first_block.json)
and [per-launch evidence](../benchmarks/results/qwen_precision_first_block_launches.json).

The same exact integer contract was evaluated in software for all 24
layers and the 151,936-entry tied vocabulary. It selects token 32, the
same as FP64, with 0.99510 raw-logit cosine. This is a software
feasibility result for one calibrated position-zero token, not yet
full-RTL inference or a model-wide benchmark.
[Software evidence](../benchmarks/results/qwen_precision_contract.json).

```sh
python -m python.tools.rtl_qwen_precision_pos0 qwen2-local sim/verilator/build/test_npu_packed_wide qwen-precision-pos0 --layers 1
python -m python.tools.analyze_qwen_precision_contract qwen2-local qwen-contract.json
python -m python.tools.rtl_qwen_precision_pos0 qwen2-local sim/verilator/build/test_npu_packed_wide qwen-swiglu-real --isolated-swiglu
```

The full precision RTL replay can resume at verified layer boundaries
with the identical simulator executable using `--layers 24 --resume`.

### Signed-wide on-chip token selection

The final greedy instruction compares complete signed 48-bit dot sums
before any requantization. One chunk emits only a 12-byte record
(global uint32 token and sign-extended INT64 score), choosing the
lowest token ID on equal scores. Host reduction compares actual
hardware winners at identical global weight scale.

A real isolated partial-vocabulary fixture used the **actual**
precision layer-0 residual, numerical RTL final RMSNorm, and 33 official
tied-embedding rows [131060, 131093). All three chunk winner records
were exact. Token 131070 matched FP64 rank 1 with 0.99998087 logit
cosine (126,260 cycles including normalization), compared with rank 6
for the previous narrow partial-vocabulary diagnostic. This is not
full-model generation. [Evidence](../benchmarks/results/qwen_precision_partial_vocab.json).

```sh
python -m python.tools.verify_qwen_precision_vocabulary qwen2-local sim/verilator/build/test_npu_packed_wide qwen-precision-pos0 qwen-vocab-real --partial --start 131060 --count 33 --chunk-rows 16
```
