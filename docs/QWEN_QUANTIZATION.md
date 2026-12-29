# Qwen2 precision study: weight error versus activation error

The objective is to choose a weight transport and numerical format from measured
accuracy and memory demand, not by assuming lower bits work. The pinned
official Qwen2-0.5B checkpoint and tokenizer, existing frozen offline format
table, and seven new diagnostic prompts were selected before evaluation.
Prompts cover natural text, arithmetic, code, a factual completion, dialogue,
science and a 33-token passage. Every prompt is evaluated at two generation
positions (14 choices); the second is supplied the FP64 first token so every
candidate uses the same history. First mismatch is the first free-running
divergence; later scores after a mismatch are not free-running continuations.

This is a small **software-only quality diagnostic**, not a representative
language benchmark. It evaluates raw logits, choice rank and agreement, not
answers' correctness or perplexity. No new RTL decode or silicon measurements
are inferred from it.

## Matched weight codes, floating versus integer activation arithmetic

| Candidate | FP64 top-1 matches | FP64 rank ≤5 | Mean logit cosine | Valid selections |
|---|---:|---:|---:|---:|
| FP64 | 14/14 | 14/14 | 1.00000 | 14/14 |
| W12, float activation | 14/14 | 14/14 | .99998 | 14/14 |
| W12, frozen INT16 activation | 11/14 | 14/14 | .98844 | 14/14 |
| W8, float activation | 13/14 | 14/14 | .99605 | 14/14 |
| W8, frozen INT16 activation | 7/14 | 12/14 | .98573 | 12/14 |
| W4, float activation | 0/14 | 1/14 | .38158 | 14/14 |
| W4, frozen INT16 activation | 0/14 | 0/14 | .34384 | 14/14 |

Each floating and integer pair uses identical symmetric per-tensor weight
codes and positive uint8 multiplier/binary-shift scales; all projection
matrices and the tied vocabulary are quantized, while the original checkpoint
embedding lookup is retained. Integer activation data uses the existing
frozen signed-16 contract, including exact rounding, RMSNorm, causal GQA,
RoPE, softmax and SwiGLU. Weight-only floating mode keeps float biases,
normalization and activation operations. No held-out FP activations choose
binary points. A vectorized dyadic reference is independently tested against
the existing Fraction-based numerical kernels.

The W8 INT16 science prompt was rejected on position 4, layer 19 because an
operand exceeded the balanced-byte representation range; both generation
choices remain invalid, not zero-rank observations. Mean cosine excludes
invalid choices. W12 produced no observed signed INT16 endpoint hits in
47,803,856 tracked outputs. W8 produced one endpoint hit before its failure;
W4 had 18 confirmed projection clips. This shows the W12 quality gap cannot
be explained merely by observed saturation; quantization resolution, residual
and nonlinear/attention arithmetic or narrow reference margins matter.

The previously verified Sky prompt is included as a separate regression,
excluded from the seven-prompt counts. W12 integer winners 279 and 3930, signed
scores 9,957,938 and 11,162,456 and both final norm hashes exactly reproduce
the prior actual RTL fixture. This validates the software study's contract
on the known fixture; it is not new hardware execution.

## Independent decoder/head ablation

Same seven prompts with FP64 activations, original embedding lookups and
independently varied decoder and output head precisions:

| Decoder / head | Top-1 | Rank ≤5 | Mean cosine |
|---|---:|---:|---:|
| FP64 / W12 | 14/14 | 14/14 | .999999 |
| FP64 / W8 | 12/14 | 14/14 | .999738 |
| FP64 / W4 | 5/14 | 7/14 | .924891 |
| FP64 / W4 rowwise | 8/14 | 14/14 | .992508 |
| W8 / FP64 | 13/14 | 14/14 | .996312 |
| W8 / W12 | 13/14 | 14/14 | .996311 |
| W8 / W8 | 13/14 | 14/14 | .996050 |
| W4 / FP64 | 0/14 | 0/14 | .425617 |

The independent cross-product evaluator reproduces all joint W12/W8/W4
token IDs, ranks and logit cosine values (within 1e-10). Rowwise W4 uses an
experimental real-valued output-row scale and is **not** a currently
supported exact integer selector format. Different head row scales must be
converted to a common score domain before argmax; original embeddings were
kept fixed so this is not a proof of a shared quantized tied storage layout.

## Payload and architecture decision

A fresh dense stream of 494.03 million weights ideally needs about 988 MB
in two byte planes, 741 MB packed W12, 494 MB at W8 or 247 MB at W4, before
scales, alignment, activation and cache traffic. The tied 151,936 × 896
vocabulary matrix is about 27.6% of dense weights. The verified cached decode
read about 992 MB including approximately 272.54 MB vocabulary traffic.
W4 decoder/W8 head and W4 decoder/W16 head would ideally require about
315 MB and 451 MB respectively, not counting overhead; these are not
validated numerical configurations.

**Recommendation:** retain W12 as the exact transport baseline; avoid global
W4, and do not enable W8 by default despite good weight-only agreement.
First improve integer activation formats using a disjoint offline calibration
set and explicitly support problematic ranges. Then evaluate mixed-precision
W8/W12 with row/group-scaled candidates, count scale bytes, and implement
packed arithmetic only after the quality gate. At 100 tokens/s even ideal
247 MB W4 requires 24.7 GB/s raw memory bandwidth.

[Integer and weight-only study](../benchmarks/results/qwen_quantization_study.json)
· [Independent decoder/head study](../benchmarks/results/qwen_head_precision_study.json)

```sh
python -m python.tools.qwen_quantization_study qwen2-local benchmarks/results/qwen_calibration_v1.json study.json
python -m python.tools.qwen_head_precision_study qwen2-local head-study.json
python -m unittest python.tests.test_qwen_quantization_study
```

## Offline activation format pilot

A two-bucket format table (position zero versus all subsequent positions)
was fit from the original 38 calibration tokens, retaining the same one spare
bit. It does not observe FP64 values on diagnostic or confirmation inputs.
Merging the buckets reproduces the existing global format exactly. The
existing W12 global result is independently reproduced on all 14 diagnostic
choices; four separately predeclared confirmation prompts add eight choices.

| Software W12 INT16 format | Diagnostic top-1 | Confirmation top-1 | Valid choices | Diagnostic / confirmation mean cosine |
|---|---:|---:|---:|---:|
| Frozen global | 11/14 | 5/8 | 22/22 | .98844 / .98539 |
| Frozen position buckets | 12/14 | 7/8 | 20/22 | .99994 / .99984 |
| Validity-gated global fallback estimate | 14/14 | 7/8 | 22/22 | .99938 / .99984 |

The bucketed science prompt fails the balanced representation guard at
position 4, layer 19, so both diagnostic generation choices are invalid.
Mean cosine excludes invalid choices. A deterministic **software estimate**
uses the global result for that prompt after the representability error,
without using FP64 rankings to choose a format. In this same-history suite
it gives 21/22 total top-1 matches versus 16/22 for global calibration.
Deployment would require actual guard detection and prefix replay or a
safe dynamic-scale policy, then new RTL and broader held-out validation.
Do not enable the bucket table by default or claim free-running generation
accuracy from this pilot.

[Calibration experiment and exact tables](../benchmarks/results/qwen_activation_calibration_study.json)

```sh
python -m python.tools.qwen_activation_calibration_study qwen2-local benchmarks/results/qwen_calibration_v1.json activation-study.json
```
