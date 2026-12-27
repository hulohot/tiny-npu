"""Bounded two-position Qwen2 signed-16 attention/cache experiment.

All numerical runtime edge values are actual prior RTL outputs. FP64 is
used only for fixed fixture calibration and comparison; constant RoPE
coefficients are host-packed, and host reconstructs layout/cache bytes
(no host activation arithmetic). Position zero retains the established
one-visible-key identity path. This is a verification fixture rather
than a deployable calibration or throughput claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from python.tools.rtl_qwen_precision_pos0 import Execution, raw, digest
from python.tools.verify_qwen_precision_rmsnorm import frac_for, codes
from python.tools.verify_qwen_block import actual_layer, fp_reference
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, TOKEN, D, V, H, KV, L

WIDTH = D // H
THETA = 1_000_000.0


def rotary_coeff(position):
    inv = 1.0 / THETA ** (np.arange(0, WIDTH, 2, dtype=float) / WIDTH)
    return np.cos(position * inv), np.sin(position * inv)


def fp_rotate(a, position):
    h = a.reshape(-1, WIDTH)
    c, s = rotary_coeff(position)
    lo,hi = np.split(h,2,axis=1)
    return np.concatenate((lo*c-hi*s,hi*c+lo*s),axis=1).ravel()


def fp_block(x, b, position, cache):
    """FP64 causal GQA reference; used solely for fixture calibration."""
    def rms(a,g):return a/np.sqrt(np.mean(a*a)+1e-6)*g
    n=rms(x,b["g1"])
    q=b["wq"]@n+b["bq"];k=b["wk"]@n+b["bk"];v=b["wv"]@n+b["bv"]
    qr=fp_rotate(q,position);kr=fp_rotate(k,position)
    cache.append((kr.copy(),v.copy()))
    keys=np.stack([z[0].reshape(KV,WIDTH) for z in cache])
    values=np.stack([z[1].reshape(KV,WIDTH) for z in cache])
    qh=qr.reshape(H,WIDTH)
    scores=np.zeros((H,position+1));probs=np.zeros_like(scores)
    context=[]
    for h in range(H):
        kv=h//(H//KV)
        scores[h]=keys[:,kv]@qh[h]/np.sqrt(WIDTH)
        e=np.exp(scores[h]-np.max(scores[h])); probs[h]=e/e.sum()
        context.append(probs[h]@values[:,kv])
    ctx=np.concatenate(context)
    attn=b["wo"]@ctx;r=x+attn
    n2=rms(r,b["g2"])
    gate=b["w1"]@n2;up=b["w_up"]@n2
    gated=(gate/(1+np.exp(-gate)))*up
    down=b["w2"]@gated
    return dict(rms1=n,Q=q,K=k,V=v,Qrot=qr,Krot=kr,attention_logits=scores,
                attention_probs=probs,context=ctx,attention_output=attn,residual1=r,
                rms2=n2,gate=gate,up=up,gated=gated,down=down,output=r+down)


def actual_rotate(run,name,a,fa,position,fy):
    if position==0 and fa==fy:return a
    h=a.reshape(-1,WIDTH)
    c,s=rotary_coeff(position)
    # Q14 constants encode +/-1 exactly and are always within signed range.
    fc=14
    c=np.tile(np.asarray(codes(c,fc),dtype=np.int64),len(h))
    s=np.tile(np.asarray(codes(s,fc),dtype=np.int64),len(h))
    lo,hi=np.split(h,2,axis=1);lo,hi=lo.ravel(),hi.ravel()
    # Products are scaled on hardware. Use one spare binary point for
    # pre-add terms because a rotation's terms can individually be larger.
    ft=min(fa,fy)
    p0=run.vec(name+"_lo_cos","mul",lo,c,fa,fc,ft)
    p1=run.vec(name+"_hi_sin","mul",hi,-s,fa,fc,ft)
    p2=run.vec(name+"_hi_cos","mul",hi,c,fa,fc,ft)
    p3=run.vec(name+"_lo_sin","mul",lo,s,fa,fc,ft)
    low=run.vec(name+"_low","add",p0,p1,ft,ft,fy)
    high=run.vec(name+"_high","add",p2,p3,ft,ft,fy)
    return np.concatenate((low.reshape(-1,WIDTH//2),high.reshape(-1,WIDTH//2)),axis=1).ravel()


def align_cache(run,name,arr,f,common):
    if f==common:return arr.copy()
    return run.vec(name,"add",arr,np.zeros_like(arr),f,0,common)


def dot_scaled(run,name,x,fx,m,fw,fy,extra_shift=0):
    """Numerical RTL four-plane projection with live integer weights."""
    shift=fx+fw+extra_shift-fy
    if shift<0:
        if shift < -7:raise ValueError("dot upscale exceeds uint8 multiplier")
        return run.projection_codes(name,x,m,2**(-shift),0)
    return run.projection_codes(name,x,m,1,shift)


class CachedExecution(Execution):
    def softmax(self,name,x,fx):
        # Import the new precision opcode lazily, preserving old position-zero.
        from python.tools.compile_precision_softmax import compile_precision_softmax
        from python.tests.test_precision_softmax_rtl import golden
        packed=compile_precision_softmax(x.tolist(),fx)
        y=np.asarray(golden(x.tolist(),fx,1,0,False),dtype=np.int64)
        return self.launch(name,packed,dict(input=raw(x),output=raw(y)),raw(y))


def layer_formats(fp_in,b,fp,choose=frac_for):
    """Collect edge binary points; reusable with independent offline calibration."""
    formats={k:choose(fp[k]) for k in ("rms1","Q","K","V","Qrot","Krot",
        "context","attention_logits","attention_output","rms2","gate","up","gated","down")}
    formats["residual"]=choose(np.concatenate((fp_in,fp["residual1"],fp["output"])))
    for label,bkey in (("Q","bq"),("K","bk"),("V","bv")):
        formats[label+"_proj"]=choose(fp[label]-b[bkey])
    return formats


def block(run,x,fx,fp_in,b,fp,layer,position,cache,outdir,formats=None):
    """Independent exact numerical kernels compose actual cache append/read."""
    pre=f"pos{position:02d}_layer{layer:02d}_"
    f=layer_formats(fp_in,b,fp) if formats is None else formats
    rf=f["residual"]
    if fx!=rf:x=run.vec(pre+"residual_input_format","add",x,np.zeros_like(x),fx,0,rf)
    fa=f["rms1"];a=run.rms(pre+"rms1",x,rf,b["g1"],fa)
    qkv={}
    for label,wkey,bkey in (("Q","wq","bq"),("K","wk","bk"),("V","wv","bv")):
        fy=f[label];pf=f[label+"_proj"];bf=frac_for(b[bkey])
        p=run.projection(pre+label+"_proj",a,fa,b[wkey],pf,12)
        bias=np.asarray(codes(b[bkey],bf),dtype=np.int64)
        qkv[label]=(run.vec(pre+label+"_bias","add",p,bias,pf,bf,fy),fy)
    q,fq=qkv["Q"];k,fk=qkv["K"];v,fv=qkv["V"]
    fqr=f["Qrot"];fkr=f["Krot"]
    qr=actual_rotate(run,pre+"Q_rope",q,fq,position,fqr)
    kr=actual_rotate(run,pre+"K_rope",k,fk,position,fkr)
    # Store actual current rotated K and unrotated V; layout is host-managed.
    cache.append((kr.copy(),fkr,v.copy(),fv))
    cp=outdir/pre.rstrip("_")
    cp.mkdir(parents=True,exist_ok=False)
    (cp/"K.bin").write_bytes(raw(kr));(cp/"V.bin").write_bytes(raw(v))
    cache_manifest=dict(position=position,layer=layer,key_frac=fkr,value_frac=fv,
                         key_sha256=digest(raw(kr)),value_sha256=digest(raw(v)),
                         visible_keys=len(cache))
    (cp/"cache.json").write_text(json.dumps(cache_manifest,indent=2)+"\n")
    if position==0:
        context=np.repeat(v.reshape(KV,WIDTH),H//KV,axis=0).ravel()
        fc=fv
    else:
        # Align live historical K/V binary points by actual RTL conversion.
        fk0=min(z[1] for z in cache);fv0=min(z[3] for z in cache)
        keys=np.stack([align_cache(run,pre+f"key_{j}_align",z[0],z[1],fk0).reshape(KV,WIDTH) for j,z in enumerate(cache)])
        vals=np.stack([align_cache(run,pre+f"value_{j}_align",z[2],z[3],fv0).reshape(KV,WIDTH) for j,z in enumerate(cache)])
        qh=qr.reshape(H,WIDTH);fc=f["context"]
        fs=min(f["attention_logits"],fqr+fk0+3)
        context=[]
        for h in range(H):
            kv=h//(H//KV)
            scores=dot_scaled(run,pre+f"head{h:02d}_scores",qh[h],fqr,keys[:,kv],fk0,fs,3)
            probability=run.softmax(pre+f"head{h:02d}_softmax",scores,fs)
            context.append(dot_scaled(run,pre+f"head{h:02d}_weighted",probability,14,vals[:,kv].T,fv0,fc))
        context=np.concatenate(context)
    afout=f["attention_output"];attn=run.projection(pre+"attn_out",context,fc,b["wo"],afout,12)
    r=run.vec(pre+"residual1","add",x,attn,rf,afout,rf)
    fa=f["rms2"];a=run.rms(pre+"rms2",r,rf,b["g2"],fa)
    fg,fu,fgp=(f[k] for k in ("gate","up","gated"))
    gate=run.projection(pre+"gate",a,fa,b["w1"],fg,12)
    up=run.projection(pre+"up",a,fa,b["w_up"],fu,12)
    gated=run.vec(pre+"swiglu","swiglu",gate,up,fg,fu,fgp)
    df=f["down"];down=run.projection(pre+"down",gated,fgp,b["w2"],df,12)
    y=run.vec(pre+"residual2","add",r,down,rf,df,rf)
    return y,rf,cache_manifest


def load_position_zero(ckpt,artifact,run,cache,fpc,layers):
    """Recover *actual* position-zero K/V outputs from the archived run.

    The exact prior simulator and source provenance are checked; each
    byte vector must match its original launch record and independent
    model contract. The FP64 trace calibrates formats only.
    """
    artifact=Path(artifact)
    source=(artifact/"actual-source.txt").read_text().splitlines()
    if source[:2]!=["3337bce805a7403cc1c82f39837722b144e8baec",
                   "35e303967a6ffa906b64d9bd3c52c03644cc92c6"] or not source[2].startswith("23fa3fad85105825c6f870ca1070b17434dbd1cd78067b64a5f375c97468e2db"):
        raise ValueError("Unexpected archived position-zero source")
    root=artifact/"qwen-precision"
    old=json.loads((root/"report.json").read_text())
    selection=json.loads((artifact/"qwen-vocabulary"/"report.json").read_text())
    if (selection["model_sha256"]!=MODEL_SHA or selection["count"]!=V or
        selection["actual_token"]!=32 or selection["fp64_token"]!=32 or
        selection["residual_sha256"]!=old["completed_layers"][-1]["output_sha256"]):
        raise ValueError("Archived actual selected next token does not match this fixture")
    records={r["name"]:r for r in json.loads((root/"progress.json").read_text())}
    oracle=json.loads((Path(__file__).resolve().parents[2]/"benchmarks/results/qwen_cached_precision_contract.json").read_text())
    prev=[r for r in oracle["completed_layers"] if r["position"]==0]
    if (old["model_sha256"]!=MODEL_SHA or old["token_id"]!=TOKEN or
        old["simulator_sha256"]!="23fa3fad85105825c6f870ca1070b17434dbd1cd78067b64a5f375c97468e2db" or
        len(old["completed_layers"])!=L or len(prev)!=L):
        raise ValueError("Invalid full position-zero manifest")
    report=[]
    fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
    for i in range(layers):
        g=fp_block(fp,actual_layer(ckpt,i),0,fpc[i]);fp=g["output"]
        item=old["completed_layers"][i];gold=prev[i]
        if item["output_sha256"]!=gold["output_sha256"] or not item["exact_integer"]:
            raise ValueError("Position-zero residual independent check mismatch")
        values=[]
        for label in ("K","V"):
            name=f"layer{i:02d}_{label}_bias";actual=(root/name/"actual_output.bin").read_bytes()
            h=digest(actual)
            if len(actual)!=2*KV*WIDTH or records[name]["output_sha256"]!=h:
                raise ValueError(f"Position-zero actual cache provenance mismatch {name}")
            if h!=gold["cache"]["key_sha256" if label=="K" else "value_sha256"]:
                raise ValueError(f"Position-zero cache independent check mismatch {name}")
            values.append(np.frombuffer(actual,dtype="<i2").astype(np.int64))
        k,v=values;fk=frac_for(g["K"]);fv=frac_for(g["V"])
        if (fk,fv)!=(gold["cache"]["key_frac"],gold["cache"]["value_frac"]):
            raise ValueError("Position-zero cache binary points mismatch")
        cache[i].append((k,fk,v,fv))
        cp=run.path/f"pos00_layer{i:02d}";cp.mkdir()
        (cp/"K.bin").write_bytes(raw(k));(cp/"V.bin").write_bytes(raw(v))
        cr=dict(position=0,layer=i,key_frac=fk,value_frac=fv,key_sha256=digest(raw(k)),
                value_sha256=digest(raw(v)),visible_keys=1,source="verified archived actual RTL")
        (cp/"cache.json").write_text(json.dumps(cr,indent=2)+"\n")
        # Copy actual residual bytes, not golden output, for independent
        # position-zero corpus audit and optional vocabulary replay.
        residual=(root/f"layer{i:02d}_residual2"/"actual_output.bin").read_bytes()
        if digest(residual)!=item["output_sha256"]:
            raise ValueError("Archived actual residual file mismatch")
        at=run.path/f"pos00_layer{i:02d}_residual2";at.mkdir()
        (at/"actual_output.bin").write_bytes(residual)
        report.append(dict(position=0,token_id=TOKEN,cache=cr,**item))
    return report


def verify(directory,simulator,outdir,layers=1,tokens=(TOKEN,32),reuse_position_zero=None):
    ckpt=Checkpoint(directory);run=CachedExecution(simulator,outdir)
    outdir=run.path
    cache=[[] for _ in range(layers)];fpc=[[] for _ in range(layers)]
    reports=[]
    try:
        if reuse_position_zero:
            reports=load_position_zero(ckpt,reuse_position_zero,run,cache,fpc,layers)
        for pos,token in enumerate(tokens):
            if pos==0 and reuse_position_zero:continue
            fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
            fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64)
            for layer in range(layers):
                b=actual_layer(ckpt,layer);g=fp_block(fp,b,pos,fpc[layer]);offset=len(run.records)
                pred=digest(raw(x))
                x,fx,cache_report=block(run,x,fx,fp,b,g,layer,pos,cache[layer],outdir)
                fp=g["output"];y=x.astype(float)/2.0**fx
                r=dict(position=pos,token_id=token,layer=layer,predecessor_sha256=pred,
                       output_sha256=digest(raw(x)),residual_frac=fx,cache=cache_report,
                       fp64_cosine=float(np.dot(y,fp)/(np.linalg.norm(y)*np.linalg.norm(fp))),
                       fp64_mae=float(np.mean(abs(y-fp))),exact_integer=True,
                       launches=len(run.records)-offset,cycles=sum(t["cycles"] for t in run.records[offset:]))
                reports.append(r)
                (outdir/"report.json").write_text(json.dumps(dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,
                    tokens=list(tokens),scope="Two fixed-token position-zero/past-cache numerical RTL fixture; not full autoregressive generation.",
                    simulator_sha256=run.sim_sha,completed_layers=reports),indent=2)+"\n")
                print(json.dumps(r),flush=True)
    finally:ckpt.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint_dir","simulator","outdir"):ap.add_argument(k,type=Path)
    ap.add_argument("--layers",type=int,default=1,choices=range(1,L+1))
    ap.add_argument("--reuse-position-zero",type=Path,help="Verified prior full position-zero artifact directory")
    args=ap.parse_args();verify(args.checkpoint_dir,args.simulator,args.outdir,args.layers,reuse_position_zero=args.reuse_position_zero)
