"""Pack one pinned, trained miniature Llama checkpoint for numerical Tiny NPU RTL.

No checkpoint weights or generated memory images are tracked. Only numeric
BF16 safetensors are read, after exact SHA-256 checks; no external Python model
code or pickle is executed. Floating-point comparisons measure approximation
error, not hardware correctness (the fixed-point golden is the RTL oracle).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from python.tools.quantize_matrix import quantize_matrix

MODEL_ID = "Maykeye/TinyLLama-v0"
REVISION = "298338802ab94432b917bcce11382aa151aee50f"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
HASHES = {
    "config.json": "92d9f842bbff69a6646eb69472d5f342ad832e718c079bf04d605ae4a4634dfd",
    "model.safetensors": "c302246d91e2854ff350e52a79938a818c203186c2f0671213ce372a0289cd91",
    "tokenizer.json": "608ef1b5bb4bbfe6d3fdff0a5d3a4baaef0fd99fa678311a1e013bf5b37cd2a0",
}
D, H, F, L, V = 64, 16, 256, 8, 32000
CONTEXT_LIMIT = 16
ROPE_THETA = 10000.0
EPSILON = 1e-6


@dataclass
class Model:
    embedding: np.ndarray
    layers: list[dict]
    norm: np.ndarray
    lm_head: np.ndarray


@dataclass
class QuantizedModel:
    model: Model
    blocks: list[dict]
    final_gamma: list[int]
    head_weights: list[int]
    head_scale: list[int]
    parameter_clip_counts: dict


def checked_file(directory: Path, name: str) -> Path:
    path = Path(directory) / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected SHA256 for {name}")
    return path


def validate_config(config: dict) -> None:
    expected = {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": D, "num_attention_heads": H, "num_hidden_layers": L,
        "intermediate_size": F, "vocab_size": V, "rms_norm_eps": EPSILON,
        "hidden_act": "silu", "tie_word_embeddings": False,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected pinned Llama configuration")
    if config.get("num_key_value_heads", H) != H or config.get("rope_theta", ROPE_THETA) != ROPE_THETA:
        raise ValueError("Unexpected head sharing or rotary frequency")
    if config.get("rope_scaling") or config.get("attention_bias") or config.get("mlp_bias"):
        raise ValueError("Unsupported architecture variant")


def load_model(directory: Path) -> Model:
    validate_config(json.loads(checked_file(directory, "config.json").read_text()))
    data = checked_file(directory, "model.safetensors").read_bytes()
    # Safetensors header: u64 little-endian JSON length, then JSON, then
    # raw tensors. The pinned file contains BF16 only. Decode bit patterns
    # exactly to FP32 before promoting to NumPy FP64 for reference arithmetic.
    header_len, = struct.unpack_from("<Q", data)
    if not 0 < header_len < min(len(data) - 8, 1 << 20):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(data[8:8 + header_len])
    body = memoryview(data)[8 + header_len:]
    intervals = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        a, b = entry["data_offsets"]
        if not (0 <= a < b <= len(body)) or entry["dtype"] != "BF16":
            raise ValueError(f"Invalid BF16 tensor: {name}")
        if b - a != 2 * math.prod(entry["shape"]):
            raise ValueError(f"Tensor size mismatch: {name}")
        intervals.append((a, b))
    last = 0
    for a, b in sorted(intervals):
        if a != last:
            raise ValueError("Unexpected overlap or gap in safetensors")
        last = b
    if last != len(body):
        raise ValueError("Unexpected trailing safetensors bytes")

    used = set()

    def tensor(name, shape):
        entry = header[name]
        if tuple(entry["shape"]) != shape:
            raise ValueError(f"Unexpected tensor shape: {name}")
        a, b = entry["data_offsets"]
        value = (np.frombuffer(body[a:b], dtype="<u2").astype("<u4") << 16).view("<f4")
        value = value.astype(np.float64).reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite model tensor: {name}")
        used.add(name)
        return value

    embedding = tensor("model.embed_tokens.weight", (V, D))
    lm_head = tensor("lm_head.weight", (V, D))
    norm = tensor("model.norm.weight", (D,))
    layers = []
    for i in range(L):
        p = f"model.layers.{i}."
        # HF Linear stores [output,input]; hardware GEMM expects [input,output].
        layer = {
            "g1": tensor(p + "input_layernorm.weight", (D,)),
            "g2": tensor(p + "post_attention_layernorm.weight", (D,)),
            "wq": tensor(p + "self_attn.q_proj.weight", (D, D)).T,
            "wk": tensor(p + "self_attn.k_proj.weight", (D, D)).T,
            "wv": tensor(p + "self_attn.v_proj.weight", (D, D)).T,
            "wo": tensor(p + "self_attn.o_proj.weight", (D, D)).T,
            "w1": tensor(p + "mlp.gate_proj.weight", (F, D)).T,
            "w_up": tensor(p + "mlp.up_proj.weight", (F, D)).T,
            "w2": tensor(p + "mlp.down_proj.weight", (D, F)).T,
        }
        # Old HF serialization includes rounded BF16 inverse-frequency buffers.
        # Validate against config; reference uses canonical configured theta.
        freq = tensor(p + "self_attn.rotary_emb.inv_freq", (D // H // 2,))
        expected = ROPE_THETA ** (-2 * np.arange(D // H // 2) / (D // H))
        if not np.allclose(freq, expected, rtol=0.005, atol=0):
            raise ValueError("Unexpected rotary frequency buffer")
        layers.append(layer)
    if used != set(header) - {"__metadata__"}:
        raise ValueError("Unexpected unused model tensors")
    return Model(embedding, layers, norm, lm_head)


def rms(x, gamma):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPSILON) * gamma


def fp_reference(model: Model, tokens: list[int]):
    """Independent FP64 Llama pre-norm causal attention and gated MLP."""
    x = model.embedding[tokens].copy()
    width = D // H
    pos = np.arange(len(tokens), dtype=np.float64)
    freq = ROPE_THETA ** (-2.0 * np.arange(width // 2) / width)
    ang = pos[:, None] * freq[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rope(a):
        a = a.reshape(len(tokens), H, width)
        lo, hi = np.split(a, 2, axis=-1)
        return np.concatenate((lo * cos - hi * sin, lo * sin + hi * cos), axis=-1)

    states = []
    for block in model.layers:
        n = rms(x, block["g1"])
        q = rope(n @ block["wq"]).transpose(1, 0, 2)
        k = rope(n @ block["wk"]).transpose(1, 0, 2)
        v = (n @ block["wv"]).reshape(len(tokens), H, width).transpose(1, 0, 2)
        scores = q @ k.transpose(0, 2, 1) / math.sqrt(width)
        scores = np.where(np.triu(np.ones((len(tokens), len(tokens)), dtype=bool), 1), -np.inf, scores)
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        context = (p @ v).transpose(1, 0, 2).reshape(len(tokens), D)
        x = x + context @ block["wo"]
        n = rms(x, block["g2"])
        gate = n @ block["w1"]
        activated = gate / (1.0 + np.exp(-gate))
        x = x + (activated * (n @ block["w_up"])) @ block["w2"]
        states.append(x.copy())
    return states, (rms(x[-1:], model.norm) @ model.lm_head.T).ravel()


def q4(a, name, counts):
    codes = np.rint(a * 16)
    counts[name] = int(np.count_nonzero((codes < -128) | (codes > 127)))
    return np.clip(codes, -128, 127).astype(np.int8).ravel().astype(int).tolist()


def quantize_model(model: Model) -> QuantizedModel:
    counts = {}
    blocks = []
    for i, layer in enumerate(model.layers):
        b = {"weight_scales": {}}
        for name, a in layer.items():
            if name.startswith("w"):
                values, pair = quantize_matrix(a)
                b[name] = values.astype(int).ravel().tolist()
                b["weight_scales"][name] = pair
            else:
                b[name] = q4(a, f"block{i}.{name}", counts)
        blocks.append(b)
    qhead, pair = quantize_matrix(model.lm_head)
    return QuantizedModel(model, blocks, q4(model.norm, "final.gamma", counts),
                          qhead.astype(int).ravel().tolist(), pair, counts)


def make_packed_spec(model: QuantizedModel, tokens: list[int], *, greedy=True,
                     memory_word_bytes=32, tile_rows=256, ucode_base=0x9800,
                     prefetch_vocab=False):
    if not 1 <= len(tokens) <= CONTEXT_LIMIT or any(type(t) is not int or not 0 <= t < V for t in tokens):
        raise ValueError(f"Use 1..{CONTEXT_LIMIT} valid token IDs")
    if prefetch_vocab and not greedy:
        raise ValueError("Vocabulary prefetch requires greedy hardware selection")
    counts = dict(model.parameter_clip_counts)
    embedded = model.model.embedding[tokens]
    spec = dict(tokens=len(tokens), hidden=D, ffn=F, heads=H,
                kv_heads=H, architecture="llama", rope_theta=ROPE_THETA,
                blocks=model.blocks, input_codes=q4(embedded, "input", counts),
                residual_frac=4, ucode_base=ucode_base,
                strided_heads=True, reuse_workspace=True, compact_workspace=True,
                audit_layers=True, align_ddr=True, memory_word_bytes=memory_word_bytes,
                stream_projections=prefetch_vocab,
                lm_head=dict(vocab=V, tile_rows=tile_rows, weights=model.head_weights,
                             weight_scale=model.head_scale, greedy=greedy,
                             gamma=model.final_gamma, prefetch=prefetch_vocab))
    # Independent fixed-point and floating-point references for exact
    # same prefix, including the actual model's untied vocabulary head.
    from python.tests.generate_packed_fixture import reference
    golden, raw = reference(spec)
    states, fp = fp_reference(model.model, tokens)
    quant = raw.astype(np.float64) * math.ldexp(model.head_scale[0], -model.head_scale[1]) / 16
    top, fp_top = int(np.argmax(raw)), int(np.argmax(fp))
    stats = []
    for i, fp_state in enumerate(states):
        a = golden[f"block{i}.output"]
        stats.append(dict(layer=i, mae=float(np.mean(abs(a.astype(float) / 16 - fp_state))),
                          fp_max_abs=float(np.max(abs(fp_state))),
                          saturated_codes=int(np.count_nonzero((a == -128) | (a == 127))),
                          values=int(a.size)))
    report = dict(checkpoint=MODEL_ID, revision=REVISION, sha256=HASHES["model.safetensors"],
                  token_ids=tokens, residual_frac=4, parameter_clipped_codes=counts,
                  layer_residuals=stats, quantized_reference_argmax=top, fp64_argmax=fp_top,
                  quantized_ties=int(np.count_nonzero(raw == raw[top])),
                  fp64_rank_of_quantized_token=int(np.count_nonzero(fp > fp[top])) + 1,
                  logits_mae=float(np.mean(abs(quant - fp))),
                  logits_max_error=float(np.max(abs(quant - fp))),
                  quantized_top5=np.argsort(-raw, kind="stable")[:5].tolist(),
                  fp64_top5=np.argsort(-fp, kind="stable")[:5].tolist(),
                  note="Fixed-point RTL golden is the verification oracle; FP64 report is model approximation error. The RTL RMS epsilon and Q6 rotation coefficient approximations differ from floating-point.")
    return spec, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir", type=Path)
    p.add_argument("outdir", type=Path)
    p.add_argument("--tokens", type=int, nargs="+")
    p.add_argument("--prompt", default="Once upon")
    p.add_argument("--full-logits", action="store_true")
    p.add_argument("--memory-word-bytes", type=int, choices=(8,16,32), default=32)
    p.add_argument("--prefetch-vocab", action="store_true", help="Enable existing streamed projections and double-buffered vocabulary GEMM")
    p.add_argument("--tile-rows", type=int, default=256)
    p.add_argument("--ucode-base", type=lambda v: int(v,0), default=0x9800)
    args = p.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(checked_file(args.checkpoint_dir, "tokenizer.json")))
    ids = args.tokens if args.tokens is not None else tokenizer.encode(args.prompt).ids
    if args.outdir.exists():
        raise ValueError("Use a fresh fixture directory")
    model = quantize_model(load_model(args.checkpoint_dir))
    spec, report = make_packed_spec(model, ids, greedy=not args.full_logits,
                                    memory_word_bytes=args.memory_word_bytes,
                                    tile_rows=args.tile_rows, ucode_base=args.ucode_base,
                                    prefetch_vocab=args.prefetch_vocab)
    from python.tests.generate_packed_fixture import generate
    generate(args.outdir, spec, require_overlap=args.prefetch_vocab)
    report["decoded_prompt"] = tokenizer.decode(ids)
    report["quantized_token_text"] = tokenizer.decode([report["quantized_reference_argmax"]])
    report["fp64_token_text"] = tokenizer.decode([report["fp64_argmax"]])
    (args.outdir / "checkpoint_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
