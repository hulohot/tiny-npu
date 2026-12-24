"""Host-orchestrated greedy autoregressive generation using actual RTL output.

The entire prefix is recompiled and rerun per step; no KV cache. Default mode
selects from raw signed INT32 logits; optional hardware mode reads a token ID.
The independent reference is a verifier, never the selector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from python.tools.pack_tiny_gpt2_checkpoint import compile_checkpoint


def select_token(raw: bytes, vocab: int) -> int:
    if len(raw)!=4*vocab or vocab<=0:
        raise ValueError("Wrong byte count for signed INT32 vocabulary logits")
    return int(np.argmax(np.frombuffer(raw,dtype="<i4")))


def select_hardware_token(raw: bytes,vocab: int) -> int:
    if len(raw)!=4 or vocab<=0:
        raise ValueError("Wrong byte count for hardware token")
    token=int.from_bytes(raw,"little")
    if token>=vocab:
        raise ValueError("Hardware token outside vocabulary")
    return token


def greedy_loop(initial, steps, vocab, eos, execute, context_limit=16, hardware=False):
    """execute(prefix, index) returns actual raw logits bytes and diagnostics."""
    if type(steps) is not int or steps<0 or not 1<=len(initial)<=context_limit:
        raise ValueError("Invalid prompt length or generation count")
    if type(vocab) is not int or vocab<=0 or not 0<=eos<vocab:
        raise ValueError("Invalid vocabulary or EOS")
    if any(type(t) is not int or not 0<=t<vocab for t in initial):
        raise ValueError("Invalid token IDs")
    tokens=list(initial)
    records=[]
    reason="max_new_tokens"
    for i in range(steps):
        if len(tokens)>=context_limit:
            reason="context_limit"
            break
        raw, diagnostic=execute(tuple(tokens),i)
        token=(select_hardware_token if hardware else select_token)(raw,vocab)
        records.append({"prefix":list(tokens),"selected_token":token,**diagnostic})
        tokens.append(token)
        if token==eos:
            reason="eos"
            break
    return {"prompt_tokens":list(initial),"generated_tokens":tokens[len(initial):],
            "tokens":tokens,"steps":records,"stop_reason":reason}


def generate(checkpoint: Path, simulator: Path, outdir: Path, prompt_tokens: list[int],
             steps: int, residual_frac: int=11, ucode_base: int=0xE000, hardware: bool=False, reuse_workspace: bool=False, compact_workspace: bool=False):
    checkpoint=checkpoint.resolve(strict=True)
    simulator=simulator.resolve(strict=True)
    outdir=outdir.resolve()
    outdir.mkdir(parents=True,exist_ok=False)
    def execute(prefix, i):
        directory=outdir/f"step_{i:03d}"
        report=compile_checkpoint(checkpoint,directory,list(prefix),residual_frac,True,ucode_base,hardware,reuse_workspace,False,compact_workspace)
        actual_logits=directory/("actual_token.bin" if hardware else "actual_logits.bin")
        if actual_logits.exists():
            raise RuntimeError("Refusing stale RTL output")
        begin=time.monotonic()
        run=subprocess.run([str(simulator),str(directory)],cwd=directory,check=False,
                           text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-begin
        (directory/"rtl.log").write_text(run.stdout)
        if run.returncode or not actual_logits.is_file():
            raise RuntimeError(f"RTL verification failed at step {i}; see {directory/'rtl.log'}")
        raw=actual_logits.read_bytes()
        actual=(select_hardware_token if hardware else select_token)(raw,50257)
        comparison=report["logits"]
        if actual!=comparison["quantized_reference_argmax"]:
            raise RuntimeError("RTL token disagrees with independent quantized reference")
        match=re.search(r"program finished execution in (\d+) cycles",run.stdout)
        if not match: raise RuntimeError("Missing RTL completion cycle count")
        print(f"step {i}: RTL token {actual}, FP64 {comparison['fp64_argmax']}, cycles {match.group(1)}",flush=True)
        return raw,{"fp64_argmax":comparison["fp64_argmax"],
                    "quantized_reference_argmax":comparison["quantized_reference_argmax"],
                    "fp64_match":actual==comparison["fp64_argmax"],
                    "logit_mae":comparison["mae"],"cycles":int(match.group(1)),
                    "wall_seconds":elapsed}
    result=greedy_loop(prompt_tokens,steps,50257,50256,execute,hardware=hardware)
    (outdir/"generation.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Generated token IDs:",result["generated_tokens"],"stop:",result["stop_reason"])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("simulator",type=Path)
    parser.add_argument("outdir",type=Path,help="Fresh output directory")
    parser.add_argument("--tokens",nargs="+",type=int,default=[15496,995,0])
    parser.add_argument("--steps",type=int,default=3)
    parser.add_argument("--residual-frac",type=int,choices=[4,10,11],default=11)
    parser.add_argument("--hardware",action="store_true",help="Use on-chip token selection")
    parser.add_argument("--reuse-workspace",action="store_true")
    parser.add_argument("--compact-workspace",action="store_true")
    parser.add_argument("--ucode-base",type=lambda v:int(v,0),default=0xE000)
    args=parser.parse_args()
    generate(args.checkpoint,args.simulator,args.outdir,args.tokens,args.steps,args.residual_frac,args.ucode_base,args.hardware,args.reuse_workspace,args.compact_workspace)

if __name__=="__main__":
    main()
