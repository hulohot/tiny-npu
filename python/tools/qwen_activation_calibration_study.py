"""Offline position-bucket activation-scale diagnostic, software only.

Fit separate first-position and subsequent-position W12 formats from the
same fixed calibration corpus, retaining one spare headroom bit. Evaluate
both policies on the previously defined diagnostic suite and a separately
predeclared confirmation suite; never choose scales from evaluation data.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import tempfile
import numpy as np
from python.tools.qwen_general import tokenizer, validate_calibration, calibration_format, merge_formats, LIMIT
from python.tools.qwen_quantization_study import PROMPTS, ObservedInteger, quantize_layer, metrics
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, D,V,L
from python.tools.verify_qwen_block import actual_layer
from python.tools.verify_qwen_precision_rmsnorm import codes,frac_for
from python.tools.rtl_qwen_precision_cached import fp_block,block,layer_formats
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.rtl_qwen_precision_pos0 import digest

CONFIRM=(
    ("natural","The young musician opened her"),
    ("arithmetic","Nine times nine is"),
    ("code","def triple(value):\n    return"),
    ("science","Plants use sunlight to produce"),
)


def fallback_summary(rows):
    """Compute a same-history validity-gated fallback estimate.

    This selects global results only when bucketed reports a numerical
    representability failure, independent of FP64 scores. A deployed
    runtime would need to detect the error and replay the prefix; this
    is not an implementation or a free-running quality claim.
    """
    result={}
    for split in ("diagnostic","confirmation"):
        vals=[];fallbacks=0
        for p in rows:
            if p["split"]!=split:continue
            fall=False
            for step in p["steps"]:
                if "error" in step["bucketed"]:fall=True
                vals.append(step["global" if fall else "bucketed"])
                fallbacks+=int(fall)
        valid=[x for x in vals if "error" not in x]
        result[split]=dict(total=len(vals),valid=len(valid),top1=sum(x["top1"] for x in valid),
            rank_le5=sum(x["fp64_rank"]<=5 for x in valid),fallbacks=fallbacks,
            mean_cosine=float(np.mean([x["logit_cosine"] for x in valid])) if valid else None)
    return result


def evaluate(directory,calibration,outfile):
    cal=json.loads(Path(calibration).read_text());validate_calibration(cal)
    tok=tokenizer(directory);ck=Checkpoint(directory)
    report=dict(scope="Software-only W12 integer activation format experiment; diagnostic and independent confirmation prompts; no new RTL execution.",
                model=MODEL_ID,model_sha256=MODEL_SHA,revision=REVISION,calibration_sha256=digest(Path(calibration).read_bytes()),
                policy="Two position buckets, position zero and position >=1, fitted from original calibration sequences with same one spare bit.",prompts=[])
    try:
        gamma=ck.tensor("model.norm.weight",(D,))
        # Compute the bucket statistics offline, by layer with all known
        # calibration positions; no evaluation/held-out tensor is used.
        tables=[[{} for _ in range(L)] for _ in (0,1)];final=[16,16]
        ids=[c["tokens"] for c in cal["corpus"]]
        hidden=[[ck.tensor("model.embed_tokens.weight",(V,D),row=t) for t in row] for row in ids]
        for layer in range(L):
            b=actual_layer(ck,layer)
            for h in hidden:
                cache=[]
                for pos,x in enumerate(h):
                    g=fp_block(x,b,pos,cache)
                    merge_formats(tables[int(pos>0)][layer],layer_formats(x,b,g,calibration_format))
                    h[pos]=g["output"]
            print("calibration layer",layer+1,flush=True)
        for h in hidden:
            for pos,x in enumerate(h):
                norm=x/np.sqrt(np.mean(x*x)+1e-6)*gamma
                bucket=int(pos>0);final[bucket]=min(final[bucket],calibration_format(norm))
        # Merging the independent buckets must exactly reproduce v1.
        for i,f in enumerate(cal["layers"]):
            assert f=={k:min(tables[0][i][k],tables[1][i][k]) for k in f}
        assert min(final)==cal["final_frac"]
        report["bucketed_formats"]={"layers":tables,"final_frac":final}
        prompts=[("diagnostic",c,t) for c,t in PROMPTS]+[("confirmation",c,t) for c,t in CONFIRM]
        if set(t for _,_,t in prompts)&set(c["text"] for c in cal["corpus"]):raise ValueError("calibration/eval overlap")
        rows=[dict(split=split,category=c,prompt=t,prompt_tokens=tok.encode(t,add_special_tokens=False).ids,steps=[]) for split,c,t in prompts]
        if any(not 1<=len(r["prompt_tokens"])<LIMIT for r in rows):raise ValueError("prompt length")
        report["prompts"]=rows
        modes=("FP64","global","bucketed")
        caches=[{m:[[] for _ in range(L)] for m in modes} for _ in rows]
        failures=[{} for _ in rows]
        peak=max(float(abs(embedding_rows(ck,a,min(a+8192,V))).max()) for a in range(0,V,8192))
        _,(mult,shift)=weight_quant(np.array([peak]),12);factor=math.ldexp(mult,-shift)
        with tempfile.TemporaryDirectory(prefix="qwen-bucketed-") as tmp:
            for step in range(2):
                states=[];poses=[]
                for i,row in enumerate(rows):
                    ids=row["prompt_tokens"] if step==0 else [row["steps"][0]["FP64"]["token"]]
                    start=0 if step==0 else len(row["prompt_tokens"]);poses.append(list(range(start,start+len(ids))))
                    vectors=[ck.tensor("model.embed_tokens.weight",(V,D),row=t) for t in ids]
                    states.append({"FP64":vectors,"global":[(np.array(codes(v,frac_for(v)),dtype=np.int64),frac_for(v)) for v in vectors],
                        "bucketed":[(np.array(codes(v,frac_for(v)),dtype=np.int64),frac_for(v)) for v in vectors]})
                for layer in range(L):
                    b=actual_layer(ck,layer);q,_=quantize_layer(b,12)
                    for i,st in enumerate(states):
                        st["FP64"]=[fp_block(x,b,pos,caches[i]["FP64"][layer])["output"] for x,pos in zip(st["FP64"],poses[i])]
                        for mode in ("global","bucketed"):
                            if mode in failures[i]:continue
                            sw=ObservedInteger(q);out=[]
                            try:
                                for (x,fx),pos in zip(st[mode],poses[i]):
                                    f=cal["layers"][layer] if mode=="global" else tables[int(pos>0)][layer]
                                    y,fy,_=block(sw,x,fx,None,b,None,layer,pos,caches[i][mode][layer],Path(tmp)/f"{i}_{mode}",formats=f)
                                    out.append((y,fy))
                                st[mode]=out
                            except ValueError as e:failures[i][mode]=f"pos{pos} layer{layer}: {e}"
                    print("eval step",step+1,"layer",layer+1,flush=True)
                norms=[]
                for i,st in enumerate(states):
                    x=st["FP64"][-1];norm={"FP64":x/np.sqrt(np.mean(x*x)+1e-6)*gamma}
                    for mode in ("global","bucketed"):
                        if mode in failures[i]:continue
                        x,fx=st[mode][-1];ff=cal["final_frac"] if mode=="global" else final[int(poses[i][-1]>0)]
                        norm[mode]=ObservedInteger({}).rms("final_norm",x,fx,gamma,ff)
                    norms.append(norm)
                scores=[{m:[] for m in n} for n in norms]
                for a in range(0,V,8192):
                    w=embedding_rows(ck,a,min(a+8192,V));wc=np.clip(np.rint(w/factor),-2047,2047).astype(np.int64)
                    for i,n in enumerate(norms):
                        for m,x in n.items():scores[i][m].append((w if m=="FP64" else wc)@x)
                for i,row in enumerate(rows):
                    ref=np.concatenate(scores[i]["FP64"])
                    entry={m:metrics(ref,np.concatenate(s)) for m,s in scores[i].items()}
                    for m,e in failures[i].items():entry[m]={"error":e}
                    row["steps"].append(entry)
                Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        report["summary"]={}
        for split in ("diagnostic","confirmation"):
            sub=[p for p in rows if p["split"]==split]
            result={}
            for mode in modes:
                vals=[s[mode] for p in sub for s in p["steps"]]
                valid=[x for x in vals if "error" not in x]
                result[mode]=dict(top1=sum(x["top1"] for x in valid),rank_le5=sum(x["fp64_rank"]<=5 for x in valid),valid=len(valid),total=len(vals),mean_cosine=float(np.mean([x["logit_cosine"] for x in valid])) if valid else None)
            report["summary"][split]=result
        report["validity_gated_fallback_estimate"]=fallback_summary(rows)
        Path(outfile).write_text(json.dumps(report,indent=2)+"\n")
        print("SUMMARY",json.dumps(report["summary"]),flush=True)
    finally:ck.close()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("calibration",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();evaluate(a.checkpoint,a.calibration,a.output)
