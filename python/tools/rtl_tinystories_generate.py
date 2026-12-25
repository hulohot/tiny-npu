"""Greedy host autoregression with a verified on-chip token, research-only.

The actual four RTL output bytes feed the next prefix. Optional K/V
caching reuses actual DDR projection bytes for incremental decoding.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from python.tests.generate_packed_fixture import generate as write_fixture
from python.tools.pack_tinystories_checkpoint import (
    CONTEXT_LIMIT, CACHE_CONTEXT_LIMIT, V, checked_file, load_model, make_packed_spec,
)
from python.tools.rtl_greedy_generate import greedy_loop, select_hardware_token
from python.tools.kv_cache import fresh_cache, prepare_cached_fixture, read_verified_cache

def run_verified_step(simulator, directory, report):
    output=directory/"actual_token.bin"
    if output.exists():
        raise RuntimeError("Refusing stale RTL token output")
    start=time.monotonic()
    # All stdout is written immediately, including failure messages.
    with (directory/"rtl.log").open("w") as log:
        run=subprocess.run([str(simulator),str(directory)],cwd=directory,
                           check=False,stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.monotonic()-start
    if run.returncode or not output.is_file():
        raise RuntimeError(f"RTL verification failed; see {directory/'rtl.log'}")
    raw=output.read_bytes()
    actual=select_hardware_token(raw,V)
    if actual!=report["quantized_reference_argmax"]:
        raise RuntimeError("RTL token disagrees with independent quantized reference")
    log=(directory/"rtl.log").read_text()
    match=re.search(r"program finished execution in (\d+) cycles",log)
    if not match or "PASS: 8 independent DDR layer snapshots and guards" not in log:
        raise RuntimeError("Missing RTL completion or layer-audit evidence")
    diagnostic={"quantized_reference_argmax":report["quantized_reference_argmax"],
                "fp64_argmax":report["fp64_argmax"],
                "fp64_match":actual==report["fp64_argmax"],
                "fp64_rank_of_quantized_token":report["fp64_rank_of_quantized_token"],
                "logits_mae":report["logits_mae"],
                "cycles":int(match.group(1)),"wall_seconds":elapsed}
    print(f"RTL token {actual}, FP64 {diagnostic['fp64_argmax']}, cycles {diagnostic['cycles']}",flush=True)
    return raw,diagnostic

def generate(checkpoint_dir, simulator, outdir, prompt, steps, token_ids=None, kv_cache=False,prefetch_vocab=False,align_ddr=None,memory_word_bytes=8):
    from tokenizers import Tokenizer
    checkpoint_dir=Path(checkpoint_dir).resolve(strict=True)
    simulator=Path(simulator).resolve(strict=True)
    outdir=Path(outdir).resolve()
    tokenizer=Tokenizer.from_file(str(checked_file(checkpoint_dir,"tokenizer.json")))
    ids=token_ids if token_ids is not None else tokenizer.encode(prompt).ids
    limit=CACHE_CONTEXT_LIMIT if kv_cache else CONTEXT_LIMIT
    if not 1<=len(ids)<=CONTEXT_LIMIT:
        raise ValueError(f"Initial prompt must have 1..{CONTEXT_LIMIT} tokens (prefill workspace limit)")
    model=load_model(checkpoint_dir)
    outdir.mkdir(parents=True,exist_ok=False)
    cache=fresh_cache(len(model[2])) if kv_cache else None
    def execute(prefix,i):
        nonlocal cache
        directory=outdir/f"step_{i:03d}"
        spec,report=make_packed_spec(model,list(prefix),greedy=True,strided_heads=True,cached_context=kv_cache,prefetch_vocab=prefetch_vocab,align_ddr=align_ddr,memory_word_bytes=memory_word_bytes)
        if kv_cache:
            if not prefetch_vocab:spec["ucode_base"]=0xa000
            layout=prepare_cached_fixture(directory,spec,cache,require_overlap=prefetch_vocab)
        else:
            write_fixture(directory,spec,require_overlap=prefetch_vocab)
        (directory/"checkpoint_report.json").write_text(json.dumps(report,indent=2)+"\n")
        raw,diagnostic=run_verified_step(simulator,directory,report)
        if kv_cache:
            if f"PASS: {2*len(cache)} independent DDR K/V cache tensors and guards" not in (directory/"rtl.log").read_text():
                raise RuntimeError("Missing RTL K/V cache verification")
            cache=read_verified_cache(directory,layout)
            diagnostic.update(cache_tokens=layout["cache_tokens"],computed_tokens=layout["tokens"],
                              cache_bytes=sum(x["nbytes"] for x in layout["cache_outputs"]))
        if prefetch_vocab:
            overlap=re.search(r"PROFILE overlap gemm_dma=(\d+)",(directory/"rtl.log").read_text())
            if not overlap or int(overlap.group(1))==0:
                raise RuntimeError("Missing measured GEMM/DMA overlap")
            diagnostic["gemm_dma_overlap_cycles"]=int(overlap.group(1))
        return raw,diagnostic
    result=greedy_loop(ids,steps,V,50256,execute,context_limit=limit,hardware=True)
    result["kv_cache"]=kv_cache
    result["prefetch_vocab"]=prefetch_vocab
    result["align_ddr"]=prefetch_vocab if align_ddr is None else align_ddr
    result["memory_word_bytes"]=memory_word_bytes
    result["decoded_text"]=tokenizer.decode(result["tokens"])
    (outdir/"generation.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Generated:",repr(result["decoded_text"]),"IDs:",result["generated_tokens"],"stop:",result["stop_reason"],flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path)
    p.add_argument("simulator",type=Path)
    p.add_argument("outdir",type=Path)
    p.add_argument("--prompt",default="Once upon")
    p.add_argument("--tokens",type=int,nargs="+")
    p.add_argument("--steps",type=int,default=3)
    p.add_argument("--kv-cache",action="store_true",help="Reuse verified RTL K/V bytes across launches")
    p.add_argument("--prefetch-vocab",action="store_true",help="Overlap greedy vocabulary GEMM with next DDR load")
    p.add_argument("--align-ddr",action=argparse.BooleanOptionalAction,default=None,
                   help="Match SRAM/DDR load lanes (default enabled with prefetch)")
    p.add_argument("--memory-word-bytes",type=int,choices=(8,16,32),default=8)
    a=p.parse_args()
    generate(a.checkpoint_dir,a.simulator,a.outdir,a.prompt,a.steps,a.tokens,a.kv_cache,a.prefetch_vocab,a.align_ddr,a.memory_word_bytes)

if __name__=="__main__":
    main()
