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
This is the first-layer result that preceded the complete 24-layer
nonzero-position proof below.

An isolated partial vocabulary check from the actual nonzero-position
layer-0 residual also passed numerical final normalization and all three
actual wide winner records for 33 tied rows [131060,131093). The
selected token 131062 matches FP64 rank 1; integer-reference logit
cosine is 0.99997985. The check took 126,260 simulated cycles including
normalization. [Evidence](../benchmarks/results/qwen_cached_partial_vocab.json).


## Full checkpoint cached validation

The hosted numerical RTL run restored the archived **actual**
position-zero residuals, rotated keys and values, and the actual
selected next token 32, checking source, simulator, checkpoint and
cache SHA256 provenance. It then executed position one across all
24 layers with two visible keys. Every residual and K/V pair across
both positions matched the independent integer contract exactly.
Actual final normalization and all 149 vocabulary chunks again used
the actual preceding RTL residual, not an FP64 activation.

| Metric | Position zero | Cached position one |
|---|---:|---:|
| Generated global token | 32 | 13 |
| FP64 top-token rank | 1 | 1 |
| Decoder residuals / K/V pairs exact | 24/24 | 24/24 |
| Decoder kernel launches | 941 | 2,269 |
| Decoder simulated cycles | 146,128,211 | 149,822,951 |
| Final norm + vocabulary simulated cycles | 53,042,022 | 53,042,022 |
| Total simulated cycles | 199,170,233 | 202,864,973 |
| Integer-reference logit cosine to FP64 | 0.99510068 | 0.99992377 |

The second actual winning signed score is 80,155,927; the second
final residual SHA256 is
`2c426dd1b2d1e34582c5ac33a9df0f47b088a1d929b9532468e51e09c00f7745`.
The cosine measures all independently computed integer-reference
logits against the FP64 reference; the actual RTL verifies each raw
chunk winner and retained intermediate, not a dump of every logit.

Evidence: [machine-readable actual summary](../benchmarks/results/qwen_cached_full.json),
[successful hosted run](https://github.com/hulohot/tiny-npu/actions/runs/52002440908)
and [numerical outputs and logs](https://github.com/hulohot/tiny-npu/actions/runs/52002440908/artifacts/17935357203)
(14-day Actions retention). Exact source head
`175ec782bd90c03e394ff3b9dac91cf29bcff141`, archive SHA256
`9af184cb0f908b75d68e1a68ecc0d2f2b891a0f9c5d9c5e9f4ecadeced52a37f`.

This proves two consecutive tokens from one calibrated input and
actual host-managed cache reuse. It does not establish arbitrary
prompt prefill, longer context, production quantization, persistent
hardware cache residency, physical Fmax or silicon performance. The
100 tok/s TinyStories GPT-2 physical projection is a separate earlier
benchmark; Qwen2 requires substantial memory-bandwidth and runtime
optimization before a comparable physical claim.
