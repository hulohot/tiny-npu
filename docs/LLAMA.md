# Llama-style inference

The numerical RTL supports a trained miniature Llama checkpoint and synthetic
GQA blocks. This is a simulation milestone, not a new physical implementation.
The existing GPT-2 ISA modes remain the default. The routed SKY130 benchmark
is unchanged (TinyStories GPT-2, not Llama).

## Instruction extensions

| Instruction | Flags | Arithmetic |
|---|---|---|
| LAYERNORM (0x06) | bit 2 = RMSNorm, bits 1:0 existing input format | Round-to-nearest-even signed Q4 output, gamma only in RMS mode, epsilon 2^-16 |
| GELU (0x07) | bit 1 = SiLU, bit 0 existing Q10 selection | Signed Q4/Q10 SiLU with an offline-generated 256-entry LUT |
| VEC_MUL (0x09) | bit 0 = Q4 multiply; default Q7 | Rounded arithmetic shift (half toward positive infinity), then signed INT8 saturation |

RMSNorm reuses the existing 32-cycle restoring square root and pipelined
ratio engine. It omits mean subtraction and beta. SiLU reuses the existing
activation SRAM adapter. The Q4 multiply operates on the full product before
saturation.

The integrated synthetic block executes RMSNorm, Q/K/V projections, RoPE
using position-specific Q6 rotation matrices streamed through AXI, two query
heads sharing one K/V head, causal softmax, attention output projection,
residual, second RMSNorm, gate and up projections, SiLU, Q4 elementwise
multiplication (SwiGLU), down projection and final residual. All intermediate
arithmetic executes in RTL, including the rotation GEMMs; reference data
never populates intermediate SRAM.

Run the independent numerical test via:
```sh
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build --target test_npu_transformer
ctest --test-dir sim/verilator/build -R 'NPU_Transformer|LayerNorm_Engine|GELU_Engine|Vec_Engine' --output-on-failure
```

The synthetic model has hidden dimension 4, two query heads of dimension 2,
one shared K/V head, four tokens and FFN dimension 8. The regression checks
all tensor bytes, guards, AXI payloads and causality using a future-token
perturbation. It uses the existing GEMM requantization and attention
probability approximations. The RMS epsilon is a fixed architectural choice,
not necessarily the epsilon of real Llama/Qwen checkpoints.

## Remaining work

- Validate a real trained tiny Llama-style checkpoint with model-specific
  quantization, tokenizer, logits and KV-cache decoding against a numerical reference.
- Extend supported shapes, context, cache residency and memory tiling for
  practical Llama and Qwen2 sizes.
- Re-run physical timing, area and functional tests after ISA additions;
  the prior GPT-2 layout numbers do not establish Llama throughput.


## Compiled prefill and cached decode

The opt-in `compile_blocks(..., architecture="llama", kv_heads=..., rope_theta=10000.0)`
path requires signed Q4 activations and existing supported even head widths.
The block fields are `g1`, `g2`, `wq`, `wk`, `wv`, `wo`, `w1` (gate),
`w_up` (up), `w2` (down); each matrix remains row-major [input, output]
with optional per-matrix quantization scales. Qwen-style optional biases
are compatible; RMS beta is zero/ignored. The final `lm_head` can use
untied weights and its own RMS gamma. The existing GPT-2 schema remains default.

RoPE constants are Q6 split-half block-diagonal rotation matrices,
one per absolute token position, with equal Q/K dimensions sharing one
load. Only constants are packed host-side: actual rotated projections
are numerical RTL GEMMs. Compact mode reuses the existing matrix slot.
Grouped-query attention shares K/V heads across groups, and cache rows
have width `kv_heads * head_width`. Cached K contains already rotated
keys; each new query and key uses its absolute position. The independent
reference computes each pair's rotation directly with array arithmetic,
rather than replaying compiler instructions, and checks exact RMS integer
rounding, SiLU, Q4 gating, all retained SRAM, layer snapshots, actual
cache bytes and logits. The same reference's full prefix is used to
verify each incremental launch, and only verified prior RTL cache bytes
enter the next launch.

```sh
ctest --test-dir sim/verilator/build -R NPU_Llama_Cache --output-on-failure
```

The synthetic regression covers a two-layer 3-token GQA block, chained
3→5 token GQA decode, repeated single-token decode with hidden64,
16 heads, FFN256, eight layers, 37 logits, and cache corruption rejection.
The small vocabulary in this regression is synthetic, not a checkpoint.

## Trained checkpoint: Maykeye/TinyLLama-v0

The actual trained, Apache-2.0 [checkpoint](https://huggingface.co/Maykeye/TinyLLama-v0)
is pinned to `298338802ab94432b917bcce11382aa151aee50f`. It has 4.62M
parameters, eight layers, hidden 64, FFN 256, sixteen four-wide heads,
32,000 vocabulary entries and an untied output projection. The host
reads only the SHA-256-verified numeric BF16 safetensors; no model code,
pickle, weights or generated images are committed. Matrix weights use
the existing representable signed INT8 scales, activations Q4, RoPE
coefficients Q6. The configured FP epsilon 1e-6 differs from the RTL
power-of-two approximation.

```sh
mkdir -p llama-local
base=https://huggingface.co/Maykeye/TinyLLama-v0/resolve/298338802ab94432b917bcce11382aa151aee50f
for file in config.json model.safetensors tokenizer.json; do
    curl -fL "$base/$file" -o "llama-local/$file"
done
python -m pip install numpy tokenizers==0.21.4
cmake -S sim/verilator -B sim/verilator/build
cmake --build sim/verilator/build --target test_npu_packed_wide
python -m python.tools.rtl_llama_generate llama-local sim/verilator/build/test_npu_packed_wide llama-generation --prompt "Once upon" --steps 6 --prefetch-vocab --ucode-base 0x9000
```

For a single launch and raw signed INT32 vocabulary logits, use
`python -m python.tools.pack_llama_checkpoint llama-local llama-logits --tokens 1 --full-logits`,
then `sim/verilator/build/test_npu_packed_wide llama-logits`. The cached
driver instead selects the actual four-byte hardware token and only
reuses the verified RTL cache bytes.

### Numerical validation and cycle counts

The actual 256-bit RTL simulator generated from prompt IDs
`[1,4612,2619]` ("Once upon") six IDs
`[260,647,31844,635,393,260]`, decoding to
"Once upon a time, there was a". Each token matches the independent
fixed-point golden **and** the FP64 argmax conditioned on the same
prefix. All 48 layer snapshots and 96 K/V tensors passed per run.
The two separate serial/prefetch launches returned byte-identical
actual tokens and cache at all six steps.

| Launch | Deterministic stalled serial | Stalled streamed/prefetched |
|---|---:|---:|
| 3-token prefill | 857,671 | 792,927 |
| Cached context 4 | 669,543 | 440,751 |
| Cached context 5 | 675,887 | 446,979 |
| Cached context 6 | 682,083 | 453,211 |
| Cached context 7 | 688,207 | 459,319 |
| Cached context 8 | 694,507 | 465,563 |

The optimized final cached token is **33.0% fewer cycles** than the
same reference serial launch; 63,860 cycles have genuine simultaneous
GEMM/DDR activity. Replaying that exact final fixture with continuous
eligible AXI reads produces **304,039 cycles**, same token and whole K/V
cache byte-for-byte. Payload 2,614,464 read bytes/token (plus protocol and
write overhead). These counts are independent of the earlier GPT-2
benchmark and do not establish a physical clock for Llama.

A first-token BOS-only launch also verified eight layer snapshots and
token 4612 ("Once"), moving from 640,223 serial to 411,279 prefetched
cycles. A separate full-logit launch returned all 32,000 raw INT32 codes
bit-exact against the fixed-point reference with the same argmax (1,750,707
cycles); no output logits are reconstructed on the host. Independent FP64 model math produces coherent greedy output;
an additional comparison against the author's published ONNX export
for four short prompts matched every next-token argmax (cosine similarity
0.9917–0.9957; mean absolute logit difference 0.2897–0.5948).
Quantization and the approximate normalization/rotation remain distinct
from exact floating-point equivalence. The checkpoint report records
error metrics and FP64 token rank at every launch.

[Machine-readable actual cycle and cache evidence](../benchmarks/results/llama_checkpoint.json)
includes hashes, token IDs, DDR payload and source provenance. The exact
numerical RTL revision is `981b47f0f83c86b965cbf301a9979a325ae97791`;
compiler revision `c5ce0fde7a04911923dcad617b348b203355cef2`.
No real Qwen2 checkpoint has been run yet. The prior TinyStories GPT-2
physical layout remains a separate baseline; new RTL needs physical
re-evaluation before an ASIC throughput claim.
