"""Weight-only cross precision ablation: decoder versus tied head.

FP64 activations and unchanged original checkpoint embedding lookups.
Quantized decoder and output head are varied independently; this isolates
weight error and does not assert tied embedding storage or RTL support.
Use exactly the versioned disjoint prompt suite from the integer study.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np

from python.tools.qwen_quantization_study import PROMPTS, BITS, quantize_layer, metrics
from python.tools.qwen_general import tokenizer, LIMIT
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, D, V, L
from python.tools.verify_qwen_block import actual_layer
from python.tools.rtl_qwen_precision_cached import fp_block
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.analyze_qwen_precision import weight_quant


def run(directory,outfile):
    tok=tokenizer(directory);ck=Checkpoint(directory)
    labels=["FP64"]+[f"W{b}" for b in BITS]
    rows=[dict(category=c,prompt=t,prompt_tokens=tok.encode(t,add_special_tokens=False).ids,steps=[]) for c,t in PROMPTS]
    if any(not 1<=len(r["prompt_tokens"])<LIMIT for r in rows):raise ValueError("invalid fixture length")
    caches=[{m:[[] for _ in range(L)] for m in labels} for _ in rows]
    report=dict(scope="Software weight-only diagnostic. Decoder and head precision varied independently with original FP64 embedding lookups, FP64 activations. No hardware or shared tied-storage claim.",model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,prompts=rows,completed_steps=0)
    try:
        gamma=ck.tensor("model.norm.weight",(D,))
        peak=max(float(abs(embedding_rows(ck,a,min(a+8192,V))).max()) for a in range(0,V,8192))
        scales={b:weight_quant(np.array([peak]),b)[1] for b in BITS}
        for step in range(2):
            states=[];positions=[]
            for row in rows:
                ids=row["prompt_tokens"] if step==0 else [row["steps"][0]["FP64/FP64"]["token"]]
                start=0 if step==0 else len(row["prompt_tokens"])
                positions.append(list(range(start,start+len(ids))))
                emb=[ck.tensor("model.embed_tokens.weight",(V,D),row=t) for t in ids]
                states.append({m:[x.copy() for x in emb] for m in labels})
            for layer in range(L):
                b=actual_layer(ck,layer)
                for i,m in enumerate(labels):
                    # Reuse exactly the global weight codes/scales from
                    # the main study, but run floating activations only.
                    if i==0:weights=b
                    else:
                        q,weights=quantize_layer(b,BITS[i-1]);del q
                    for p,st in enumerate(states):
                        st[m]=[fp_block(x,weights,pos,caches[p][m][layer])["output"] for x,pos in zip(st[m],positions[p])]
                    if i:del weights
                print(f"head study step {step+1}/2 layer {layer+1}/{L}",flush=True)
            # Batch across prompt and decoder candidates; all head choices
            # independently score the identical decoder final norm.
            norm=[]
            for st in states:
                for m in labels:
                    x=st[m][-1];norm.append(x/np.sqrt(np.mean(x*x)+1e-6)*gamma)
            X=np.stack(norm,axis=1)
            scores={m:[] for m in labels}
            # Per-row W4 head is a diagnostic candidate with float row
            # scale, requiring common-scale score handling in hardware.
            scores["W4_rowwise"]=[]
            for a in range(0,V,8192):
                w=embedding_rows(ck,a,min(a+8192,V));scores["FP64"].append(w@X)
                for b in BITS:
                    m,s=scales[b];scale=math.ldexp(m,-s);lim=(1<<(b-1))-1
                    q=np.clip(np.rint(w/scale),-lim,lim)
                    scores[f"W{b}"].append((q*scale)@X)
                scale=np.maximum(np.max(abs(w),axis=1,keepdims=True)/7,1e-20)
                scores["W4_rowwise"].append((np.clip(np.rint(w/scale),-7,7)*scale)@X)
            arrays={k:np.concatenate(v,axis=0) for k,v in scores.items()}
            for p,row in enumerate(rows):
                ref=arrays["FP64"][:,p*len(labels)]
                data={}
                for j,dec in enumerate(labels):
                    for head,arr in arrays.items():
                        data[f"{dec}/{head}"]=metrics(ref,arr[:,p*len(labels)+j])
                row["steps"].append(data)
            report["completed_steps"]=step+1
            Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        result={}
        for name in rows[0]["steps"][0]:
            vals=[r[name] for p in rows for r in p["steps"]]
            result[name]=dict(top1=sum(x["top1"] for x in vals),rank_le5=sum(x["fp64_rank"]<=5 for x in vals),total=len(vals),mean_cosine=float(np.mean([x["logit_cosine"] for x in vals])))
        report["summary"]=result
        Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        print("SUMMARY",json.dumps(result),flush=True)
    finally:ck.close()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();run(a.checkpoint,a.output)
