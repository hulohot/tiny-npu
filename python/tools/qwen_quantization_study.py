"""Software quality gate for Qwen2 weight precision and integer activations.

Compare exact checkpoint FP64, dequantized model weights with FP64
activations, and the *same* quantized weights in the frozen signed-16
integer kernel contract. Evaluate all modes on the same FP64-generated
history; the first mismatch is also the exact free-running divergence.
No held-out activation or reference outcome sets a quantization format.
This is a software experiment, not new RTL or physical evidence.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import numpy as np

from python.tools.qwen_general import tokenizer, validate_calibration, LIMIT
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, D, V, L
from python.tools.verify_qwen_block import actual_layer
from python.tools.verify_qwen_precision_rmsnorm import codes, frac_for
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.analyze_qwen_cached_contract import CachedSoftware
from python.tools.rtl_qwen_precision_cached import block, fp_block
from python.tools.rtl_qwen_precision_pos0 import raw,digest
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tests.test_precision_vector_rtl import TABLE

WEIGHTS=("wq","wk","wv","wo","w1","w_up","w2")
BITS=(12,8,4)
# Chosen before the study; disjoint from the frozen calibration corpus and
# previous three evaluation prompts. This is a small diagnostic suite,
# not a statistically representative language-model evaluation.
PROMPTS=(
    ("natural","In winter, the lake becomes"),
    ("arithmetic","Seven plus eight equals"),
    ("code","def square(x):\n    return"),
    ("fact","The capital of Italy is"),
    ("dialogue","She asked, \"Where are we going"),
    ("science","The planet closest to the Sun is"),
    ("long","After the rain stopped, the children went outside to look at the garden. They noticed that the flowers were covered in tiny drops of water and the sky was beginning to"),
)
LEGACY=("regression","The sky is")


def quantize_layer(layer,bits):
    """Use the existing positive uint8 multiplier and binary shift."""
    q={};deq={k:v for k,v in layer.items() if k not in WEIGHTS}
    for key in WEIGHTS:
        c,(m,s)=weight_quant(layer[key],bits)
        q[id(layer[key])]=(c.astype(np.int64),m,s)
        deq[key]=c.astype(float)*math.ldexp(m,-s)
    return q,deq


def round_projection(q,x,m,s):
    """The same signed-wide half-up projection contract as existing RTL."""
    if s<0:
        # A negative shift can be expressed by an unsigned multiplier only
        # if it still fits the existing physical 8-bit scale field.
        if -s>7 or m<<(-s)>255:raise ValueError("unrepresentable projection upscale")
        m<<=-s;s=0
    if not 1<=m<=255 or not 0<=s<=47:raise ValueError("unrepresentable projection scale")
    if x.min()<-32768 or x.max()>32639 or q.min()<-32768 or q.max()>32639:
        raise ValueError("operand outside balanced split range")
    a=(q@x)*m
    if s:a=(a+(1<<(s-1)))>>s
    return a


def nearest_even_pow2(x,shift):
    """Signed exact round-to-even right shift, no float/Fraction loops."""
    x=np.asarray(x,dtype=np.int64)
    if shift<=0:return x<<(-shift)
    if shift>=63:return np.zeros_like(x) # bounded inputs < 2^49
    a=np.abs(x);n=a>>shift;r=a&((1<<shift)-1);half=1<<(shift-1)
    n=n+((r>half)|((r==half)&((n&1)!=0)))
    return np.where(x<0,-n,n)


def exact_vector(op,a,b,fa,fb,fy):
    # The reference uses dyadic rationals. All intermediate numerators
    # fit INT64; avoid overflowing on final left shift by bounding before
    # saturating (any nonzero value shifted by >=16 saturates).
    a=np.asarray(a,dtype=np.int64)
    b=np.zeros_like(a) if b is None else np.asarray(b,dtype=np.int64)
    if op=="add":
        f=max(fa,fb);num=(a<<(f-fa))+(b<<(f-fb))
    elif op=="mul":
        f=fa+fb;num=a*b
    else:
        q=np.minimum(nearest_even_pow2(np.abs(a),fa-8),4096)
        i=q//16;j=q%16;table=np.asarray(TABLE,dtype=np.int64)
        sig=nearest_even_pow2(table[i]*(16-j)+table[np.minimum(i+1,256)]*j,4)
        sig=np.where(q>=4096,65536,sig);sig=np.where(a<0,65536-sig,sig)
        num=a*sig;f=fa+16
        if op=="swiglu":num=num*b;f+=fb
        elif op!="silu":raise ValueError("unknown vector op")
    shift=f-fy
    if shift<0:
        num=np.clip(num,-32768,32767)
        val=num<<min(-shift,16)
    else:val=nearest_even_pow2(num,shift)
    return np.clip(val,-32768,32767)


class ObservedInteger(CachedSoftware):
    """Exact existing integer arithmetic, with non-mutating diagnostics."""
    def __init__(self,matrices):
        self.matrices=matrices
        self.stats=defaultdict(lambda:[0,0,0]) # values, boundary hits, known projection clipping
    def observe(self,name,y,clipped=0):
        key=name.split("_",2)[-1] if name.startswith("pos") else name
        row=self.stats[key];row[0]+=y.size;row[1]+=int(np.count_nonzero((y==-32768)|(y==32767)));row[2]+=clipped
        return y
    def rms(self,name,x,fx,gamma,fy):
        return self.observe(name,super().rms(name,x,fx,gamma,fy))
    def vec(self,name,op,a,b,fa,fb,fy):
        return self.observe(name,exact_vector(op,a,b,fa,fb,fy))
    def projection(self,name,x,fx,w,fy,weight_bits=12):
        q,m,s=self.matrices[id(w)]
        return self.projection_codes(name,x,q,m,s+fx-fy)
    def projection_codes(self,name,x,wc,mult,shift):
        a=round_projection(np.asarray(wc,dtype=np.int64),np.asarray(x,dtype=np.int64),mult,shift)
        return self.observe(name,np.clip(a,-32768,32767),int(np.count_nonzero((a<-32768)|(a>32767))))


def metrics(reference,other):
    i=int(np.argmax(other));j=int(np.argmax(reference))
    p=np.partition(reference,-2)[-2:]
    norm=np.linalg.norm(reference)*np.linalg.norm(other)
    return dict(token=i,fp64_token=j,fp64_rank=int(np.count_nonzero(reference>reference[i]))+1,
                top1=i==j,reference_margin=float(p.max()-p.min()),
                reference_gap_at_selected=float(reference[j]-reference[i]),
                logit_cosine=float(np.dot(reference,other)/norm) if norm else 0.)


def mode_names():
    return ["FP64"]+[f"W{b}_{suffix}" for b in BITS for suffix in ("float","int16")]


def run(directory,calibration,outfile,include_legacy=True):
    cal=json.loads(Path(calibration).read_text());validate_calibration(cal)
    tok=tokenizer(directory);ck=Checkpoint(directory);modes=mode_names()
    prompts=list(PROMPTS)+([LEGACY] if include_legacy else [])
    rows=[]
    for group,text in prompts:
        ids=tok.encode(text,add_special_tokens=False).ids
        if not 1<=len(ids)<LIMIT or text in {c["text"] for c in cal["corpus"]}:raise ValueError("invalid held-out prompt")
        rows.append(dict(category=group,prompt=text,prompt_tokens=ids,steps=[]))
    # State per prompt and candidate. Caches are independent and persist
    # through both generated steps; no reference tensor is injected.
    cache=[{m:[[] for _ in range(L)] for m in modes} for _ in rows]
    report=dict(schema=1,scope="Software-only pinned Qwen2 diagnostic; no RTL or physical results.",
                model=MODEL_ID,model_sha256=MODEL_SHA,revision=REVISION,
                calibration_sha256=digest(Path(calibration).read_bytes()),
                policy="Same global tensor quantization codes and uint8 multiplier/shift for float and int16 projections; original embedding and FP gamma/bias for weight-only mode; frozen integer formats for int16. FP64 greedy continuation is teacher-forced; legacy sky fixture separately uses previously selected int token 279.",
                modes=modes,prompts=rows,completed_steps=0)
    failed=[{} for _ in rows]
    counters=[{m:defaultdict(lambda:[0,0,0]) for m in modes if m.endswith("int16")} for _ in rows]
    try:
        gamma=ck.tensor("model.norm.weight",(D,))
        # One globally scaled tied vocabulary per bitwidth; shared across
        # chunks so score comparisons are meaningful. Avoid storing all
        # dequantized matrices over multiple layers.
        peak=max(float(abs(embedding_rows(ck,a,min(a+8192,V))).max()) for a in range(0,V,8192))
        vocab_scales={b:weight_quant(np.array([peak]),b)[1] for b in BITS}
        with tempfile.TemporaryDirectory(prefix="qwen-quant-study-") as temp:
            root=Path(temp)
            for step in range(2):
                states=[]
                positions=[]
                for p,row in enumerate(rows):
                    ids=row["prompt_tokens"] if step==0 else [279 if row["category"]=="regression" else row["steps"][0]["FP64"]["token"]]
                    start=0 if step==0 else len(row["prompt_tokens"])
                    positions.append(list(range(start,start+len(ids))))
                    emb=[ck.tensor("model.embed_tokens.weight",(V,D),row=t) for t in ids]
                    states.append({m:[(np.asarray(codes(x,frac_for(x)),dtype=np.int64),frac_for(x)) for x in emb] if m.endswith("int16") else [x.copy() for x in emb] for m in modes if m not in failed[p]})
                for layer in range(L):
                    b=actual_layer(ck,layer)
                    # FP64 reference first. Weight-only and integer modes
                    # then use the same quantized matrix codes and scale.
                    for p,st in enumerate(states):
                        st["FP64"]=[fp_block(x,b,pos,cache[p]["FP64"][layer])["output"] for x,pos in zip(st["FP64"],positions[p])]
                    for bits in BITS:
                        q,floats=quantize_layer(b,bits)
                        fm,im=f"W{bits}_float",f"W{bits}_int16"
                        for p,st in enumerate(states):
                            st[fm]=[fp_block(x,floats,pos,cache[p][fm][layer])["output"] for x,pos in zip(st[fm],positions[p])]
                            if im in failed[p]:continue
                            engine=ObservedInteger(q);out=[]
                            try:
                                for (x,fx),pos in zip(st[im],positions[p]):
                                    y,fy,_=block(engine,x,fx,None,b,None,layer,pos,cache[p][im][layer],
                                                root/f"p{p}_{im}",formats=cal["layers"][layer])
                                    out.append((y,fy))
                                st[im]=out
                            except ValueError as exc:
                                failed[p][im]=f"position {pos}, layer {layer}: {exc}"
                                st.pop(im,None)
                            for key,values in engine.stats.items():
                                for j,v in enumerate(values):counters[p][im][key][j]+=v
                        del q,floats
                    print(f"quality step {step+1}/2 layer {layer+1}/{L}",flush=True)
                # Evaluate the complete tied vocabulary. Rows share a
                # global scale, and actual integer dot scores remain exact.
                scores=[{m:[] for m in st} for st in states]
                norms=[]
                for p,st in enumerate(states):
                    norm={}
                    for m,x in st.items():
                        if m.endswith("int16"):
                            z,fx=x[-1];eng=ObservedInteger({})
                            norm[m]=eng.rms("final_norm",z,fx,gamma,cal["final_frac"])
                            for key,vals in eng.stats.items():
                                for j,v in enumerate(vals):counters[p][m][key][j]+=v
                        else:
                            z=x[-1];norm[m]=z/np.sqrt(np.mean(z*z)+1e-6)*gamma
                    norms.append(norm)
                for a in range(0,V,8192):
                    w=embedding_rows(ck,a,min(a+8192,V))
                    for p,norm in enumerate(norms):scores[p]["FP64"].append(w@norm["FP64"])
                    for bits in BITS:
                        m,s=vocab_scales[bits];scale=math.ldexp(m,-s);lim=(1<<(bits-1))-1
                        wc=np.clip(np.rint(w/scale),-lim,lim).astype(np.int64)
                        wd=wc.astype(float)*scale
                        for p,norm in enumerate(norms):
                            fm,im=f"W{bits}_float",f"W{bits}_int16"
                            scores[p][fm].append(wd@norm[fm])
                            if im in norm:scores[p][im].append(wc@norm[im])
                for p,row in enumerate(rows):
                    reference=np.concatenate(scores[p]["FP64"]);entry={}
                    for mode,parts in scores[p].items():
                        arr=np.concatenate(parts);res=metrics(reference,arr)
                        if mode.endswith("int16"):
                            res.update(actual_score=int(arr[res["token"]]),final_norm_sha256=digest(raw(norms[p][mode])))
                        entry[mode]=res
                    for m,why in failed[p].items():entry[m]={"error":why}
                    row["steps"].append(entry)
                    print("SCORES",json.dumps(dict(prompt=row["prompt"],step=step+1,results=entry)),flush=True)
                report["completed_steps"]=step+1
                Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        # Error attribution without pretending that agreement is quality.
        summary={}
        for mode in modes:
            held=[x for x in rows if x["category"]!="regression"]
            vals=[r[mode] for p in held for r in p["steps"]]
            valid=[x for x in vals if "error" not in x]
            divergence=[next((i+1 for i,r in enumerate(p["steps"]) if not r[mode].get("top1",False)),None) for p in held]
            summary[mode]=dict(valid=len(valid),total=len(vals),top1=sum(r["top1"] for r in valid),
                rank_le5=sum(r["fp64_rank"]<=5 for r in valid),
                mean_cosine=float(np.mean([r["logit_cosine"] for r in valid])) if valid else None,
                first_free_running_divergence=divergence)
        for p,row in enumerate(rows):
            row["integer_diagnostics"]={m:dict(values=sum(v[0] for v in c.values()),boundary_hits=sum(v[1] for v in c.values()),
                confirmed_projection_clipping=sum(v[2] for v in c.values()),by_edge=dict(c)) for m,c in counters[p].items()}
        report["summary"]=summary
        Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        print("SUMMARY",json.dumps(summary),flush=True)
    finally:ck.close()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("calibration",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--no-legacy",action="store_true")
    a=p.parse_args();run(a.checkpoint,a.calibration,a.output,not a.no_legacy)
