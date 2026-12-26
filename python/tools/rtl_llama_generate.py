"""Generate tokens from the pinned trained Llama-style checkpoint using RTL.

The actual on-chip token and guarded DDR cache bytes feed the next launch.
The independent quantized full-prefix reference verifies every launch.
This host-managed simulator cache is not a persistent physical DDR runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from python.tools.kv_cache import fresh_cache, prepare_cached_fixture, read_verified_cache
from python.tools.pack_llama_checkpoint import (
    CONTEXT_LIMIT, L, V, checked_file, load_model, make_packed_spec, quantize_model,
)
from python.tools.rtl_greedy_generate import greedy_loop, select_hardware_token


def generate(checkpoint_dir, simulator, outdir, prompt, steps, token_ids=None,
             memory_word_bytes=32, tile_rows=256, ucode_base=0x9800, prefetch_vocab=False):
    from tokenizers import Tokenizer
    checkpoint_dir = Path(checkpoint_dir).resolve(strict=True)
    simulator = Path(simulator).resolve(strict=True)
    outdir = Path(outdir).resolve()
    tokenizer = Tokenizer.from_file(str(checked_file(checkpoint_dir, "tokenizer.json")))
    ids = token_ids if token_ids is not None else tokenizer.encode(prompt).ids
    if not 1 <= len(ids) <= CONTEXT_LIMIT:
        raise ValueError("Invalid initial prompt length")
    model = quantize_model(load_model(checkpoint_dir))
    outdir.mkdir(parents=True, exist_ok=False)
    cache = fresh_cache(L)

    def execute(prefix, i):
        nonlocal cache
        directory = outdir / f"step_{i:03d}"
        spec, report = make_packed_spec(model, list(prefix), memory_word_bytes=memory_word_bytes,
                                        tile_rows=tile_rows, ucode_base=ucode_base, prefetch_vocab=prefetch_vocab)
        layout = prepare_cached_fixture(directory, spec, cache, require_overlap=prefetch_vocab)
        report["decoded_prefix"] = tokenizer.decode(list(prefix))
        report["quantized_token_text"] = tokenizer.decode([report["quantized_reference_argmax"]])
        report["fp64_token_text"] = tokenizer.decode([report["fp64_argmax"]])
        (directory / "checkpoint_report.json").write_text(json.dumps(report, indent=2) + "\n")
        output = directory / "actual_token.bin"
        if output.exists():
            raise RuntimeError("Refusing stale RTL token output")
        start = time.monotonic()
        with (directory / "rtl.log").open("w") as log:
            run = subprocess.run([str(simulator), str(directory)], cwd=directory,
                                 check=False, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - start
        if run.returncode or not output.is_file():
            raise RuntimeError(f"RTL verification failed; see {directory/'rtl.log'}")
        raw = output.read_bytes()
        actual = select_hardware_token(raw, V)
        log = (directory / "rtl.log").read_text()
        cycle = re.search(r"program finished execution in (\d+) cycles", log)
        if (not cycle or f"PASS: {L} independent DDR layer snapshots and guards" not in log or
                f"PASS: {2 * L} independent DDR K/V cache tensors and guards" not in log):
            raise RuntimeError("Missing actual completion, layer or cache evidence")
        if actual != report["quantized_reference_argmax"]:
            raise RuntimeError("RTL token disagrees with independent fixed-point reference")
        cache = read_verified_cache(directory, layout)
        diagnostics = dict(cycles=int(cycle.group(1)), wall_seconds=elapsed,
                           computed_tokens=layout["tokens"], cache_tokens=layout["cache_tokens"],
                           cache_bytes=sum(x["nbytes"] for x in layout["cache_outputs"]),
                           quantized_reference_argmax=report["quantized_reference_argmax"],
                           fp64_argmax=report["fp64_argmax"],
                           fp64_match=actual == report["fp64_argmax"],
                           fp64_rank_of_quantized_token=report["fp64_rank_of_quantized_token"],
                           logits_mae=report["logits_mae"])
        print(f"RTL token {actual} / FP64 {report['fp64_argmax']}, cycles {diagnostics['cycles']}, cache {diagnostics['cache_tokens']}", flush=True)
        return raw, diagnostics

    result = greedy_loop(ids, steps, V, 2, execute, context_limit=CONTEXT_LIMIT, hardware=True)
    result["decoded_text"] = tokenizer.decode(result["tokens"])
    result["memory_word_bytes"] = memory_word_bytes
    result["prefetch_vocab"] = prefetch_vocab
    (outdir / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Generated:", repr(result["decoded_text"]), "IDs:", result["generated_tokens"],
          "stop:", result["stop_reason"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir", type=Path)
    p.add_argument("simulator", type=Path)
    p.add_argument("outdir", type=Path)
    p.add_argument("--prompt", default="Once upon")
    p.add_argument("--tokens", type=int, nargs="+")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--memory-word-bytes", type=int, choices=(8,16,32), default=32)
    p.add_argument("--prefetch-vocab", action="store_true")
    p.add_argument("--tile-rows", type=int, default=256)
    p.add_argument("--ucode-base", type=lambda v: int(v, 0), default=0x9800)
    a = p.parse_args()
    generate(a.checkpoint_dir, a.simulator, a.outdir, a.prompt, a.steps, a.tokens,
             a.memory_word_bytes, a.tile_rows, a.ucode_base, a.prefetch_vocab)


if __name__ == "__main__":
    main()
