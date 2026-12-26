"""Pack and verify K/V-cached launches; only actual RTL cache bytes are reused.

The external-memory simulator is relaunched per step. It exports actual
guarded DDR cache tensors after verification, then imports those bytes for
the next launch. This is a functional host-managed DDR cache, not an
append-only physical DDR runtime or a replacement for RTL arithmetic.
"""
from pathlib import Path
import numpy as np
from python.tools.compile_block import compile_blocks
from python.tests.generate_packed_fixture import reference


def fresh_cache(layers):
    return [{"K": [], "V": []} for _ in range(layers)]


def parse_cache(raw, layers, tokens, hidden):
    size = tokens * hidden
    if not 1 <= tokens <= 16 or layers < 1 or hidden < 1 or len(raw) != 2 * layers * size:
        raise ValueError("Invalid RTL cache size")
    signed = np.frombuffer(raw, dtype=np.int8).astype(int)
    return [{key: signed[(2*i+j)*size:(2*i+j+1)*size].tolist()
             for j,key in enumerate(("K","V"))} for i in range(layers)]


def prepare_cached_fixture(path, full_spec, cache, require_overlap=False):
    """Full-prefix spec supplies independent golden checks only.

    Input is sliced to the new row at the correct absolute position.
    All past K/V payloads come from the supplied previous RTL result.
    """
    path = Path(path)
    if path.exists():
        raise ValueError("Use a fresh cached fixture directory")
    total,d = full_spec["tokens"],full_spec["hidden"]
    if len(cache) != len(full_spec["blocks"]):
        raise ValueError("Cache layer count disagrees with model")
    cache_width = (full_spec.get("kv_heads") or full_spec.get("heads",1))*(d//full_spec.get("heads",1))
    past = len(cache[0]["K"]) // cache_width
    if past and past != total-1:
        raise ValueError("Cache length must match preceding prefix")
    spec = full_spec | {"kv_cache":cache,
                        "tokens":1 if past else total,
                        "input_codes":full_spec["input_codes"][-d:] if past else full_spec["input_codes"]}
    packed = compile_blocks(**spec)
    layout = packed.manifest
    golden,out = reference(full_spec)
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']

    def full_cache(name):
        key = name.replace("cache_", "")
        if full_spec.get("architecture")=="llama" and key.endswith(".K"):
            return golden[key.replace(".K",".rotated_K")]
        return golden.get(key+"_bias", golden[key])

    for name,t in layout["tensors"].items():
        if not t["retained"]:
            continue
        val = full_cache(name) if ".cache_" in name else golden[name]
        if past and val.size != t["nbytes"] and val.ndim == 2 and t["shape"][0] == 1:
            val = val[-1:]
        raw=val.tobytes()
        if len(raw)!=t["nbytes"]:
            raise ValueError(f"Reference shape mismatch for {name}")
        lines.append(f'{"T" if t.get("guarded",True) else "S"} {name} {t["sram"]} {raw.hex()}')
    for addr in layout["workspace_guards"]:
        lines.append(f"G {addr}")
    for entry in layout["external_checks"]:
        name=entry["tensor"]
        cached=entry.get("cache",False)
        val=full_cache(name) if cached else golden[name]
        if past and not cached:
            val=val[-1:]
        raw=val.tobytes()
        if len(raw)!=entry["nbytes"]:
            raise ValueError(f"Reference output shape mismatch for {name}")
        lines.append(f'{"C" if cached else "D"} {name} {entry["ddr"]} {raw.hex()}')
    for addr,n in layout["loads"]:
        lines.append(f"R {addr} {n}")
    head=full_spec.get("lm_head")
    if head and head.get("greedy"):
        token=int(np.argmax(out))
        lines.extend([f'O {token.to_bytes(4,"little").hex()}',f'K {token}'])
    elif head:
        lines.extend([f'O {out.tobytes().hex()}',f'L {int(np.argmax(out))}'])
    else:
        lines.append(f'O {(out[-1:] if past else out).tobytes().hex()}')
    packed.write(path)
    if require_overlap:lines.append("P 1")
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    return layout


def read_verified_cache(path, layout):
    raw=(Path(path)/"actual_cache.bin").read_bytes()
    return parse_cache(raw, layout["blocks"], layout["cache_tokens"], layout.get("cache_width",layout["hidden"]))
