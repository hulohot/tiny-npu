"""Greedy host autoregression with a verified on-chip token, research-only.

The actual four RTL output bytes feed the next prefix. This recomputes
the entire prefix; it does not cache K/V or use the reference to select.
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
    CONTEXT_LIMIT, V, checked_file, load_model, make_packed_spec,
)
from python.tools.rtl_greedy_generate import greedy_loop, select_hardware_token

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

def generate(checkpoint_dir, simulator, outdir, prompt, steps, token_ids=None):
    from tokenizers import Tokenizer
    checkpoint_dir=Path(checkpoint_dir).resolve(strict=True)
    simulator=Path(simulator).resolve(strict=True)
    outdir=Path(outdir).resolve()
    tokenizer=Tokenizer.from_file(str(checked_file(checkpoint_dir,"tokenizer.json")))
    ids=token_ids if token_ids is not None else tokenizer.encode(prompt).ids
    if not 1<=len(ids)<=CONTEXT_LIMIT:
        raise ValueError(f"Prompt must have 1..{CONTEXT_LIMIT} tokens")
    model=load_model(checkpoint_dir)
    outdir.mkdir(parents=True,exist_ok=False)
    def execute(prefix,i):
        directory=outdir/f"step_{i:03d}"
        spec,report=make_packed_spec(model,list(prefix),greedy=True,strided_heads=True)
        write_fixture(directory,spec)
        (directory/"checkpoint_report.json").write_text(json.dumps(report,indent=2)+"\n")
        return run_verified_step(simulator,directory,report)
    result=greedy_loop(ids,steps,V,50256,execute,context_limit=CONTEXT_LIMIT,hardware=True)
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
    a=p.parse_args()
    generate(a.checkpoint_dir,a.simulator,a.outdir,a.prompt,a.steps,a.tokens)

if __name__=="__main__":
    main()
