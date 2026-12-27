# Qwen2 frozen-calibration prompt runtime

The two-position fixture chose each tensor's binary point from its own FP64
trace. This runtime separates **offline calibration** from inference. A fixed
per-layer format table is generated from four short, unrelated calibration
sequences (38 tokens) and includes one additional headroom bit. Each inference
token's embedding is packed from the pinned checkpoint, and every subsequent
integer edge comes from the previous kernel output. FP64 is evaluated only to
report quality, not to choose held-out activation formats.

The current host orchestrates causal prefill one token at a time, stores actual
rotated K/V and uses the full signed-wide vocabulary result to select the next
token. The first generation starts at the last prompt position; subsequent
positions consume the previous selected token. This is not batched prefill or
a persistent hardware cache. The signed Q14 softmax limits the harness to 64
visible positions; it is not a claim that all 64 have been exercised on RTL.

## Reproduce

Use the pinned checkpoint and tokenizer described in [Qwen precision](QWEN_PRECISION_PROJECTION.md).
The [frozen calibration table](../benchmarks/results/qwen_calibration_v1.json)
is committed without weights or activation arrays.

```sh
python -m python.tools.qwen_general calibrate qwen2-local reproduced-calibration.json
python -m python.tools.qwen_general generate qwen2-local reproduced-calibration.json integer --prompt 'The sky is' --new-tokens 2
python -m python.tools.qwen_general generate qwen2-local reproduced-calibration.json actual --prompt 'The sky is' --new-tokens 2 --simulator sim/verilator/build/test_npu_packed_wide
python -m python.tools.qwen_general compare actual/report.json integer/report.json
```

The software-only reference includes exact residual and cache hashes for all
96 layer executions and two 151,936-entry greedy selections. The [hosted RTL
workflow](../.github/workflows/qwen-general-precision.yml) replays the same
held-out prompt, records actual cycles and AXI bytes per position, and compares
all hashes and both raw vocabulary winners. Compact replay discards successful
packed input images but retains actual outputs, layout and logs.

## Actual held-out RTL validation

A pinned official Qwen2-0.5B checkpoint and tokenizer were used with the
frozen, independently generated offline calibration table. The held-out prompt
`The sky is` encodes to [785, 12884, 374]. Actual RTL prefill, vocabulary
selection and cached decode produced tokens [279, 3930] (` the limit`).
This follows the actual first token into the next causal position, not a
golden continuation. All 96 layer residuals and K/V pairs (24 layers × 4
positions) and both full 151,936-entry vocabulary winners match the
independent integer oracle exactly. The first selected token is FP64 rank 2
(reference logit cosine .99123797); the second is rank 1 (.98515587) at the
same integer token history.

The serial and prefetched hosted replays produce identical hashes, signed
winning scores and AXI payloads. [Full comparison and source provenance](QWEN_PREFETCH.md#full-checkpoint-prefetch-validation)
· [Actual machine-readable results](../benchmarks/results/qwen_general_prefetch_full.json).
The 64-position interface is implemented but only four positions are
verified end-to-end in RTL here; this is not a representative quality suite.

## Quality baseline (three software prompts; first also verified in RTL)

| Held-out prompt | Visible positions | Generated text | FP64 ranks¹ | Logit cosine¹ |
|---|---:|---|---|---|
| The sky is | 4 | ` the limit` | 2, 1 | .99124, .98516 |
| One plus one equals | 5 | ` to ` | 5, 1 | .99248, .99166 |
| The little cat sat on the warm windowsill | 10 | `, and` | 1, 3 | .99499, .99676 |

¹ FP64 evaluated at the same actual integer token history, not separately
free-running generation. The first generated token differs from the FP64
greedy choice on the first two prompts; overall 3/6 selections agree at rank one. [Software suite](../benchmarks/results/qwen_general_heldout_software.json). These are initial numerical calibration
baselines, not production-quality results. Deployable calibration needs a
representative held-out evaluation and better outlier handling.

The existing 108.5 tok/s projected GPT-2 result does not apply here.
Qwen2-0.5B's 494M parameters imply roughly 494 MB/token even in INT8, before
cache and protocol overhead; INT12 stored in signed 16-bit planes requires
approximately 988 MB/token if all weights are streamed. The general replay
records actual AXI bytes and cycles for identifying where a native wide
projection or packed lower-bit path would improve the bandwidth/compute
balance. The [dual-slot precision prefetch](QWEN_PREFETCH.md) measures 17.3% fewer full cached-decode cycles, and up to 23.3% fewer isolated real-weight cycles, with exact outputs and unchanged payload. No updated physical timing or silicon throughput is established.
