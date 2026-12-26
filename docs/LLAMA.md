# Llama-style arithmetic milestone

This is a synthetic numerical transformer block, not a trained checkpoint
or new physical implementation. The existing GPT-2 ISA modes remain the
default. The routed SKY130 benchmark is unchanged (TinyStories, not Llama).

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

- Add a compiler/packer for these operators, then validate a trained tiny
  Llama-style checkpoint with model-specific quantization, tokenizer, logits
  and KV-cache decoding against a numerical reference.
- Extend supported shapes, context, cache residency and memory tiling for
  practical Llama and Qwen2 sizes.
- Re-run physical timing, area and functional tests after ISA additions;
  the prior GPT-2 layout numbers do not establish Llama throughput.
