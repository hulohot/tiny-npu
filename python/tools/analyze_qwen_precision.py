"""Numerical-only Qwen2 position-zero precision sensitivity study.

This is a software feasibility analysis, NOT RTL verification. It uses the
same pinned checkpoint and token as the real first-block experiment. The
three studies isolate the present Q4 storage calibration, weight-only
quantization with floating activations, and high-precision numerical
prototypes. No model weights or output logits are committed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from python.tests.test_qwen_block_rtl import reference as q4_reference
from python.tests.test_tiled_projection_rtl import rms_ref
from python.tools.quantize_matrix import quantize_matrix
from python.tools.rtl_qwen_pos0 import choose_frac, requant_storage, embedding_rows
from python.tools.verify_qwen_block import actual_layer, fp_reference
from python.tools.verify_qwen_projection import (
    Checkpoint, V, D, KV, H, L, MODEL_ID, REVISION, MODEL_SHA, TOKEN, quantize,
)


Q4_POLICIES=("max","p99","p999")
WEIGHT_POLICIES=("tensor8","row8","group64_8","tensor16")
PRECISION_POLICIES={"R16_A16_W16":(16,16,16),"R16_A16_W12":(16,16,12),
                    "R16_A12_W16":(16,12,16),"R24_A16_W16":(24,16,16)}


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.0


def q4_step(x,prev_frac,fp_in,fp_stage,layer,weights,strategy,index):
    peak=lambda key:float(np.max(abs(fp_stage[key])))
    if index==0:rf,qf,kf,vf,uf=7,-1,-1,8,4
    else:
        p={"max":100,"p99":99,"p999":99.9}[strategy]
        rf=choose_frac(max(float(np.percentile(abs(z),p)) for z in (fp_in,fp_stage["residual1"],fp_stage["output"])),hi=7)
        qf=choose_frac(peak("Q"));kf=choose_frac(peak("K"));vf=choose_frac(peak("V"))
        uf=choose_frac(max(peak("up"),peak("gated")),hi=4)
    codes=quantize(x,rf)[0] if prev_frac is None else requant_storage(x,prev_frac,rf)[0]
    fmt={"wq":(4,qf),"wk":(4,kf),"wv":(4,vf),"wo":(vf,rf),
         "w1":(4,4),"w_up":(4,uf),"w2":(uf,rf)}
    b={"weight_scales":{}}
    for key,(w,(mult,shift)) in weights.items():
        inf,outf=fmt[key]
        b[key]=w;b["weight_scales"][key]=[mult,shift+inf-outf]
    for key,frac in (("g1",4),("g2",4),("bq",qf),("bk",kf),("bv",vf)):
        b[key]=quantize(layer[key],frac)[0]
    _,out=q4_reference(codes,b)
    return out,rf


def approx_weight(w,policy):
    if policy=="tensor8":
        q,(m,s)=quantize_matrix(w)
        return q.astype(float)*math.ldexp(m,-s)
    if policy=="tensor16":
        scale=max(float(abs(w).max())/32767,1e-12)
        return np.rint(w/scale).clip(-32767,32767)*scale
    if policy=="row8":
        scale=np.maximum(np.max(abs(w),axis=1,keepdims=True)/127,1e-12)
        return np.rint(w/scale).clip(-127,127)*scale
    if policy=="group64_8":
        z=w.reshape(w.shape[0],-1,64)
        scale=np.maximum(np.max(abs(z),axis=2,keepdims=True)/127,1e-12)
        return (np.rint(z/scale).clip(-127,127)*scale).reshape(w.shape)
    raise ValueError("Unknown policy")


def precision_format(z,bits):
    limit=2**(bits-1)-1
    return min(24,math.floor(math.log2(limit*.94/max(float(np.max(abs(z))),1e-12))))


def code(z,frac,bits):
    lim=2**(bits-1)
    return np.clip(np.rint(z*2.0**frac),-lim,lim-1).astype(np.int64)


def sat(z,bits):
    lim=2**(bits-1)
    return np.clip(z,-lim,lim-1)


def weight_quant(w,bits):
    lim=2**(bits-1)-1
    ideal=max(float(abs(w).max())/lim,1e-20);options=[]
    for shift in range(63):
        mult=math.ceil(math.ldexp(ideal,shift))
        if 1<=mult<=255:options.append((math.ldexp(mult,-shift),mult,shift))
    scale,mult,shift=min(options)
    return np.clip(np.rint(w/scale),-lim,lim).astype(np.int16),(mult,shift)


def linear(a,af,weight,scale,of,bits,bias=None):
    mult,shift=scale
    acc=(weight.astype(np.int64)@a)*mult
    shift+=af-of
    if shift>0:acc=(acc+(1<<(shift-1)))>>shift
    elif shift<0:acc=acc<<(-shift)
    acc=sat(acc,bits)
    if bias is not None:acc=sat(acc+code(bias,of,bits),bits)
    return acc


def precision_step(x,fp_in,g,b,weights,residual_bits,activation_bits):
    rb,ab=residual_bits,activation_bits
    rf=precision_format(np.concatenate((fp_in,g["residual1"],g["output"])),rb)
    xcode=code(x,rf,rb);xd=xcode.astype(float)/2.0**rf
    gf=precision_format(b["g1"],16);gamma=code(b["g1"],gf,16).astype(float)/2.0**gf
    a=xd/np.sqrt(np.mean(xd*xd)+1e-6)*gamma
    af=precision_format(g["rms1"],ab);ac=code(a,af,ab)
    vf=precision_format(g["V"],ab)
    v=linear(ac,af,*weights["wv"],vf,ab,b["bv"])
    # Position-zero single-key attention: probability one.
    context=np.repeat(v.reshape(KV,D//H),H//KV,axis=0).ravel()
    attn=linear(context,vf,*weights["wo"],rf,rb)
    r=sat(xcode+attn,rb);rd=r.astype(float)/2.0**rf
    gf=precision_format(b["g2"],16);gamma=code(b["g2"],gf,16).astype(float)/2.0**gf
    a=rd/np.sqrt(np.mean(rd*rd)+1e-6)*gamma
    af=precision_format(g["rms2"],ab);ac=code(a,af,ab)
    gatef=precision_format(g["gate"],ab);upf=precision_format(g["up"],ab);gatedf=precision_format(g["gated"],ab)
    gate=linear(ac,af,*weights["w1"],gatef,ab)
    up=linear(ac,af,*weights["w_up"],upf,ab)
    f=gate.astype(float)/2.0**gatef
    silu=code(f/(1+np.exp(-f)),gatef,ab)
    product=silu*up;shift=gatef+upf-gatedf
    if shift>0:product=(product+(1<<(shift-1)))>>shift
    elif shift<0:product=product<<(-shift)
    product=sat(product,ab)
    down=linear(product,gatedf,*weights["w2"],rf,rb)
    return sat(r+down,rb).astype(float)/2.0**rf


def study(directory,token=TOKEN):
    ckpt=Checkpoint(directory)
    try:
        embed=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
        fp=embed.copy()
        qstates={name:(embed.copy(),None) for name in Q4_POLICIES}
        wstates={name:embed.copy() for name in WEIGHT_POLICIES}
        hstates={name:embed.copy() for name in PRECISION_POLICIES}
        layers=[]
        for i in range(L):
            layer=actual_layer(ckpt,i);g=fp_reference(fp,layer);out=g["output"]
            weights={k:quantize_matrix(w) for k,w in layer.items() if k.startswith("w")}
            row=dict(layer=i,fp_input_max=float(abs(fp).max()),fp_output_max=float(abs(out).max()),
                     gate_max=float(abs(g["gate"]).max()),gated_max=float(abs(g["gated"]).max()),q4={},weight_only={},prototypes={})
            for name,(x,frac) in qstates.items():
                y,rf=q4_step(x,frac,fp,g,layer,weights,name,i)
                qstates[name]=(y,rf);deq=y.astype(float)/2.0**rf
                row["q4"][name]=dict(residual_frac=rf,cosine=cosine(deq,out),
                                       nonzero=int(sum(y!=0)),saturated=int(sum((y==-128)|(y==127))))
            for name,x in wstates.items():
                b={k:approx_weight(w,name) if k.startswith("w") else w for k,w in layer.items()}
                y=fp_reference(x,b)["output"];wstates[name]=y
                row["weight_only"][name]=dict(cosine=cosine(y,out),mae=float(np.mean(abs(y-out))))
            high={wb:{k:weight_quant(layer[k],wb) for k in ("wv","wo","w1","w_up","w2")} for wb in (12,16)}
            for name,(rb,ab,wb) in PRECISION_POLICIES.items():
                y=precision_step(hstates[name],fp,g,layer,high[wb],rb,ab);hstates[name]=y
                row["prototypes"][name]=dict(cosine=cosine(y,out),mae=float(np.mean(abs(y-out))))
            layers.append(row);fp=out
            print(f"Layer {i} max {row['fp_output_max']:.3f}",flush=True)
        gamma=ckpt.tensor("model.norm.weight",(D,))
        fn=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
        qnorm={k:rms_ref(y,quantize(gamma,4)[0]) for k,(y,_) in qstates.items()}
        wnorm={k:x/np.sqrt(np.mean(x*x)+1e-6)*gamma for k,x in wstates.items()}
        hnorm={k:code(x/np.sqrt(np.mean(x*x)+1e-6)*gamma,precision_format(fn,PRECISION_POLICIES[k][1]),PRECISION_POLICIES[k][1]) for k,x in hstates.items()}
        step=8192
        maxabs=max(float(abs(embedding_rows(ckpt,i,min(i+step,V))).max()) for i in range(0,V,step))
        _,(m,s)=quantize_matrix(np.asarray([maxabs]));scale=math.ldexp(m,-s)
        hscales={}
        for wb in (12,16):
            _,(m,s)=weight_quant(np.asarray([maxabs]),wb);hscales[wb]=(math.ldexp(m,-s),2**(wb-1)-1)
        fp_logits=[];scores={**{f"Q4:{k}":[] for k in qnorm},**{f"W:{k}":[] for k in wnorm},**{f"P:{k}":[] for k in hnorm}}
        for a in range(0,V,step):
            w=embedding_rows(ckpt,a,min(a+step,V))
            fp_logits.append(w@fn)
            q=np.clip(np.rint(w/scale),-127,127).astype(np.int8)
            for name,n in qnorm.items():scores[f"Q4:{name}"].append(q.astype(np.int64)@n)
            for name,n in wnorm.items():
                if name=="tensor8":wq=q.astype(float)*scale
                elif name=="tensor16":
                    s=maxabs/32767;wq=np.clip(np.rint(w/s),-32767,32767)*s
                else:wq=approx_weight(w,name)
                scores[f"W:{name}"].append(wq@n)
            for name,n in hnorm.items():
                s,lim=hscales[PRECISION_POLICIES[name][2]]
                qh=np.clip(np.rint(w/s),-lim,lim).astype(np.int16)
                scores[f"P:{name}"].append(qh.astype(np.int64)@n)
        f=np.concatenate(fp_logits)
        result={}
        for key,parts in scores.items():
            r=np.concatenate(parts);i=int(np.argmax(r))
            result[key]=dict(argmax=i,fp64_rank=int(np.count_nonzero(f>f[i]))+1,logit_cosine=cosine(r,f))
        return dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token=token,
                    fp64_argmax=int(np.argmax(f)),scope="Software-only numerical feasibility, not RTL or a model-wide quality benchmark. Single token at position zero with FP64-based calibration; prototypes use floating RMS and SiLU approximation to isolate precision requirements.",
                    layers=layers,results=result)
    finally:ckpt.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();r=study(a.checkpoint_dir);a.output.write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r["results"],indent=2))


if __name__=="__main__":main()
