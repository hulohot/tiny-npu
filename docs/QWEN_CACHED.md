# Qwen2 signed-16 nonzero-position decode

This milestone extends the verified position-zero path to a two-token
fixture using the actual prior selected token (151643 → 32) and actual
host-managed K/V cache bytes. It uses the same official Qwen2-0.5B
checkpoint and shared matrix INT12 weights, signed-16 activations and
explicit binary points. FP64 chooses calibration formats and evaluates
fidelity, never supplies a runtime activation.

## Numerical architecture

- RoPE uses the Qwen2 split-half rotation and fixed per-position Q14
  sine/cosine constants. MUL16 and ADD16 perform all activation math
  on RTL; host only arranges coefficient and activation bytes.
- Each layer stores the actual rotated key and value for each position
  with its own binary point. Cached tensors are aligned by RTL ADD16,
  not a floating-point host rescale. The host manages cache layout.
- Causal grouped-query attention projects the actual query against
  the visible cached keys with the four-plane signed dot product. Head
  width 64 uses the exact 1/8 score scale.
- The new [signed-16 softmax](QWEN_SOFTMAX16.md) returns signed Q14
  probabilities with stable maximum subtraction, explicit visible prefix,
  and exact 1.0 for one visible key. The same four-plane projection
  performs the weighted sum of actual cached values.
- Residual, RMSNorm, projections, SwiGLU and wide on-chip token
  selection reuse the verified precision paths. The shared tied
  vocabulary scale makes actual 12-byte chunk winners comparable.

This proves the arithmetic for host-orchestrated numerical kernels,
not an integrated persistent DDR cache controller or deployable
quantization policy. All fixture formats depend on FP64 magnitudes.

## Verification gates

Software-only exact contract for positions 0 and 1 is stored in
[the machine-readable reference](../benchmarks/results/qwen_cached_precision_contract.json).
Position zero retains all 24 existing verified residual hashes; the
position-one software token is 13, identical to FP64, with reference
logit cosine 0.99992377. The independent software result is not RTL
evidence.

The [opt-in cached verification workflow](../.github/workflows/qwen-cached-precision.yml)
restores the prior successful position-zero run's actual output and
cache tensors, verifies their provenance and independent SHA256
values, and runs all 24 layers at position one. The prior actual
wide vocabulary result supplies token 32. It checks both positions'
residuals and cache hashes, then performs actual final normalization
and all 151,936 vocabulary rows at position one. The workflow archives
actual outputs and logs, not packed weight images.

For a fresh two-position one-layer diagnostic:

```sh
python -m python.tools.rtl_qwen_precision_cached qwen2-local sim/verilator/build/test_npu_packed_wide qwen-cached --layers 1
python -m python.tools.analyze_qwen_cached_contract qwen2-local qwen-cached-contract --layers 24
```

The previous full position-zero replay artifact remains available for
14 days; after expiry, regenerate it with the pinned workflow before
using `--reuse-position-zero`. The fixture validates two causal positions,
not general-context quality, arbitrary prompt prefill or physical
throughput.

### Real two-position first decoder block

The actual position-zero and position-one layer-0 replay passed all
134 kernel launches, including the six vector RoPE operations per
rotation, all 14 query heads' two-key dot, Q14 probability and
weighted-value kernels, and cache appends. Both complete residual
hashes and both K/V cache hashes match the independent integer
contract exactly.

| Position | Visible keys | Actual cycles | FP64 residual cosine |
|---|---:|---:|---:|
| 0 | 1 | 6,096,528 | 0.99999072 |
| 1 | 2 | 6,247,754 | 0.99999104 |

See [actual block report](../benchmarks/results/qwen_cached_first_block.json)
and [per-launch exact evidence](../benchmarks/results/qwen_cached_first_block_launches.json).
This is a real first-layer result, not yet the complete 24-layer
nonzero-position proof.

An isolated partial vocabulary check from the actual nonzero-position
layer-0 residual also passed numerical final normalization and all three
actual wide winner records for 33 tied rows [131060,131093). The
selected token 131062 matches FP64 rank 1; integer-reference logit
cosine is 0.99997985. The check took 126,260 simulated cycles including
normalization. [Evidence](../benchmarks/results/qwen_cached_partial_vocab.json).
