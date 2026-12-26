"""Real official Qwen2-0.5B one-token position-zero layer-0 RTL experiment.

This executes the entire *first decoder block* with actual checkpoint weights,
not subsequent layers, vocabulary selection, cached attention or generation.
Explicit per-edge power-of-two scales are a calibration experiment on this
single input, not a production quantization policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from python.tests.test_qwen_block_rtl import prepare_fixture
from python.tools.quantize_matrix import quantize_matrix
from python.tools.verify_qwen_projection import (
    MODEL_ID, REVISION, MODEL_SHA, CONFIG_SHA, Checkpoint, TOKEN,
    D, H, KV, F, V, quantize,
)


def actual_layer(checkpoint, index):
    p=f"model.layers.{index}."
    kv_width=KV*(D//H)
    layers={}
    for key,name,shape in (
        ("g1","input_layernorm.weight",(D,)),("g2","post_attention_layernorm.weight",(D,)),
        ("wq","self_attn.q_proj.weight",(D,D)),("wk","self_attn.k_proj.weight",(kv_width,D)),
        ("wv","self_attn.v_proj.weight",(kv_width,D)),("wo","self_attn.o_proj.weight",(D,D)),
        ("w1","mlp.gate_proj.weight",(F,D)),("w_up","mlp.up_proj.weight",(F,D)),
        ("w2","mlp.down_proj.weight",(D,F)),
        ("bq","self_attn.q_proj.bias",(D,)),("bk","self_attn.k_proj.bias",(kv_width,)),
        ("bv","self_attn.v_proj.bias",(kv_width,)),
    ):
        layers[key]=checkpoint.tensor(p+name,shape)
    return layers


def fp_reference(x,b):
    """Independent FP64 position-zero GQA decoder block."""
    def rms(a,g):return a/np.sqrt(np.mean(a*a)+1e-6)*g
    n=rms(x,b["g1"])
    q=b["wq"]@n+b["bq"]
    k=b["wk"]@n+b["bk"]
    v=b["wv"]@n+b["bv"]
    width=D//H
    qh=q.reshape(H,width)
    kh=np.repeat(k.reshape(KV,width),H//KV,axis=0)
    vh=np.repeat(v.reshape(KV,width),H//KV,axis=0)
    logits=np.sum(qh*kh,axis=1)/math.sqrt(width)
    # One visible key: every head's exact probability is one.
    prob=np.ones(H)
    context=(vh*prob[:,None]).ravel()
    attn=b["wo"]@context
    r=x+attn
    n2=rms(r,b["g2"])
    gate=b["w1"]@n2
    up=b["w_up"]@n2
    silu=gate/(1+np.exp(-gate))
    gated=silu*up
    down=b["w2"]@gated
    return dict(rms1=n,Q=q,K=k,V=v,attention_logits=logits,attention_probs=prob,
                context=context,attention_output=attn,residual1=r,rms2=n2,
                gate=gate,up=up,silu=silu,gated=gated,down=down,output=r+down)


def make_spec(x,layer,residual_frac=7):
    # The microcode defines integer arithmetic. Each edge has an explicit
    # interpretation: residual Q7, Q/K -1 fractional bits (range ±254),
    # V/context Q8, other activations Q4. At position0 attention score
    # scaling cannot change single-element softmax; it is audited only
    # against the integer reference, not FP64 score magnitudes.
    if type(residual_frac) is not int or not 4<=residual_frac<=10:
        raise ValueError("Residual fractional width must be 4..10")
    fmt={"wq":(4,-1),"wk":(4,-1),"wv":(4,8),"wo":(8,residual_frac),
         "w1":(4,4),"w_up":(4,4),"w2":(4,residual_frac)}
    block={"weight_scales":{}}
    clip={}
    codes,clip["input"]=quantize(x,residual_frac)
    for key,pair in fmt.items():
        w,(mult,shift)=quantize_matrix(layer[key])
        in_frac,out_frac=pair
        shift+=in_frac-out_frac
        if not 0<=shift<=62:raise ValueError("Invalid adjusted GEMM scale")
        block[key]=w.astype(int).ravel().tolist()
        block["weight_scales"][key]=[mult,shift]
    for key in ("g1","g2","bq","bk","bv"):
        frac=-1 if key in ("bq","bk") else 8 if key=="bv" else 4
        q,clip[key]=quantize(layer[key],frac)
        block[key]=q.astype(int).tolist()
    return dict(input_codes=codes.astype(int).tolist(),block=block),clip,fmt


def verify(checkpoint_dir,simulator,outdir,residual_frac=7):
    simulator=Path(simulator).resolve(strict=True);outdir=Path(outdir).resolve()
    if outdir.exists():raise ValueError("Use a fresh fixture directory")
    ckpt=Checkpoint(checkpoint_dir)
    try:
        x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        layer=actual_layer(ckpt,0)
    finally:
        ckpt.close()
    spec,clipping,fmt=make_spec(x,layer,residual_frac)
    layout,golden,result=prepare_fixture(outdir,spec)
    ref=fp_reference(x,layer)
    fracs=dict(rms1=4,Q=-1,K=-1,V=8,context=8,attention_output=residual_frac,
               residual1=residual_frac,rms2=4,gate=4,up=4,silu=4,gated=4,
               down=residual_frac,output=residual_frac)
    stats={}
    for name,frac in fracs.items():
        codes=golden[name]
        deq=codes.astype(float)/2.0**frac
        fp=ref[name]
        denom=np.linalg.norm(deq)*np.linalg.norm(fp)
        stats[name]=dict(frac=frac,mae=float(np.mean(abs(deq-fp))),
                         max_error=float(np.max(abs(deq-fp))),
                         cosine=float(np.dot(deq,fp)/(denom)) if denom else None,
                         saturated_codes=int(np.count_nonzero((codes==-128)|(codes==127))),
                         nonzero_codes=int(np.count_nonzero(codes)),count=int(codes.size))
    with (outdir/"rtl.log").open("w") as log:
        r=subprocess.run([str(simulator),str(outdir)],cwd=outdir,stdout=log,stderr=subprocess.STDOUT)
    log=(outdir/"rtl.log").read_text()
    cyc=re.search(r"program finished execution in (\d+) cycles",log)
    traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
    output=outdir/"actual_output.bin"
    if (r.returncode or not cyc or not traffic or
            f"PASS: {len(layout['audits'])} independent DDR layer snapshots and guards" not in log or
            not output.is_file() or output.read_bytes()!=result.tobytes()):
        raise RuntimeError(f"Actual verified block failed; see {outdir/'rtl.log'}")
    report=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,config_sha256=CONFIG_SHA,
                token_id=TOKEN,layer=0,position=0,memory_word_bytes=layout["memory_word_bytes"],
                scope="Single full decoder block at position zero; no Qwen2 generation.",
                residual_frac=residual_frac,parameter_clipped_codes=clipping,
                weight_edge_fracs=fmt,stage_metrics=stats,
                cycles=int(cyc[1]),read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                instruction_count=layout["instruction_count"],workspace_peak_end=layout["workspace_peak_end"],
                audits=len(layout["audits"]),actual_output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                rtl_log_sha256=hashlib.sha256((outdir/"rtl.log").read_bytes()).hexdigest(),
                note="Single-fixture calibration; FP64 error is distinct from exact fixed-point hardware golden. Q/K score magnitude not comparable because position0 softmax has one element; all 14 probabilities are verified independently.")
    (outdir/"block_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("simulator",type=Path);p.add_argument("outdir",type=Path)
    p.add_argument("--residual-frac",type=int,default=7)
    a=p.parse_args();verify(a.checkpoint_dir,a.simulator,a.outdir,a.residual_frac)


if __name__=="__main__":
    main()
