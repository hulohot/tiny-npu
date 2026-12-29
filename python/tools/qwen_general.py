"""Frozen offline calibration and host-orchestrated Qwen2 prompt/decode.

The inference path uses checkpoint embeddings, frozen binary-point formats,
and actual previous integer outputs. No held-out FP activation sets a format.
Software mode is a numerical oracle only; RTL mode executes the wide runner.
Maximum supported context in this harness is 64 (precision softmax limit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from python.tools.analyze_qwen_cached_contract import CachedSoftware
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.rtl_qwen_precision_cached import CachedExecution, block, fp_block, layer_formats
from python.tools.rtl_qwen_precision_pos0 import raw, digest
from python.tools.verify_qwen_block import actual_layer
from python.tools.verify_qwen_precision_rmsnorm import codes, frac_for
from python.tools.verify_qwen_precision_vocabulary import verify as verify_vocab
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, D, V, L

TOKENIZER_SHA = "f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8"
CALIBRATION_TEXTS = (
    "Once upon a time, there was a small fox.",
    "The answer to two plus three is five.",
    "A river flows through the green valley.",
    "def add(a, b): return a + b",
)
LIMIT = 64


def tokenizer(directory):
    from tokenizers import Tokenizer
    path=Path(directory)/"tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer SHA")
    return Tokenizer.from_file(str(path))


def merge_formats(dst, src):
    for key, value in src.items():
        dst[key] = min(dst.get(key, value), value)


def calibration_format(a):
    # One spare bit relative to the previous fixture format; no clipping
    # or adaptation based on a held-out prompt.
    return max(-16, frac_for(a)-1)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2)+"\n")


def calibrate(directory, output, texts=CALIBRATION_TEXTS):
    tok=tokenizer(directory);ckpt=Checkpoint(directory)
    tables=[{} for _ in range(L)];final_frac=16
    corpus=[]
    try:
        gamma=ckpt.tensor("model.norm.weight",(D,))
        for text in texts:
            ids=tok.encode(text,add_special_tokens=False).ids
            if not 1<=len(ids)<=LIMIT:raise ValueError("Calibration prompt length")
            corpus.append(dict(text=text,tokens=ids))
            cache=[[] for _ in range(L)]
            for position,token in enumerate(ids):
                x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
                for i in range(L):
                    b=actual_layer(ckpt,i);g=fp_block(x,b,position,cache[i])
                    merge_formats(tables[i],layer_formats(x,b,g,calibration_format))
                    x=g["output"]
                final_frac=min(final_frac,calibration_format(x/np.sqrt(np.mean(x*x)+1e-6)*gamma))
            print("calibrated",repr(text),len(ids),flush=True)
    finally:ckpt.close()
    out=dict(schema=1,model=MODEL_ID,model_sha256=MODEL_SHA,revision=REVISION,
             tokenizer_sha256=TOKENIZER_SHA,policy="minimum per-edge fraction across offline FP64 corpus, one additional headroom bit",
             corpus=corpus,layers=tables,final_frac=final_frac,context_limit=LIMIT)
    write_json(output,out)
    return out


def software_vocab(ckpt,sw,x,fx,fp,norm_frac):
    gamma=ckpt.tensor("model.norm.weight",(D,))
    act=sw.rms("final_norm",x,fx,gamma,norm_frac)
    fp_norm=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
    peak=max(float(abs(embedding_rows(ckpt,a,min(a+8192,V))).max()) for a in range(0,V,8192))
    _,(m,s)=weight_quant(np.asarray([peak]),12);scale=math.ldexp(m,-s)
    p=[];q=[]
    for a in range(0,V,8192):
        w=embedding_rows(ckpt,a,min(a+8192,V))
        c=np.clip(np.rint(w/scale),-2047,2047).astype(np.int64)
        q.append(c@act);p.append(w@fp_norm)
    p=np.concatenate(p);q=np.concatenate(q);i=int(np.argmax(q))
    return dict(actual_token=i,actual_score=int(q[i]),fp64_token=int(np.argmax(p)),
                fp64_rank=int(np.count_nonzero(p>p[i]))+1,
                logit_cosine=float(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q))),
                final_norm_sha256=digest(raw(act)),count=V)


def validate_calibration(cal):
    expected = {"rms1","Q","K","V","Qrot","Krot","context","attention_logits",
                "attention_output","rms2","gate","up","gated","down","residual",
                "Q_proj","K_proj","V_proj"}
    if (cal.get("schema")!=1 or cal.get("model_sha256")!=MODEL_SHA
            or cal.get("tokenizer_sha256")!=TOKENIZER_SHA or cal.get("revision")!=REVISION
            or cal.get("context_limit")!=LIMIT or len(cal.get("layers",[]))!=L):
        raise ValueError("Invalid calibration provenance")
    def valid(f):return type(f) is int and -16<=f<=16
    if not valid(cal.get("final_frac")):
        raise ValueError("Invalid final calibration binary point")
    if any(set(f)!=expected or not all(valid(v) for v in f.values()) for f in cal["layers"]):
        raise ValueError("Invalid layer calibration table")
    if not cal.get("corpus"):
        raise ValueError("Missing calibration corpus")


def generate(directory, calibration, prompt, new_tokens, outdir, simulator=None, prefetch=False, packed_w12=False):
    if prefetch and packed_w12:raise ValueError("Packed W12 and prefetch are separate RTL modes")
    if packed_w12 and simulator is None:raise ValueError("Packed W12 transport requires an RTL simulator")
    cal=json.loads(Path(calibration).read_text());tok=tokenizer(directory)
    validate_calibration(cal)
    if prompt in {c["text"] for c in cal["corpus"]}:
        raise ValueError("Use a held-out prompt, not the calibration corpus")
    ids=list(tok.encode(prompt,add_special_tokens=False).ids)
    if not ids or not 1<=new_tokens or len(ids)+new_tokens-1>LIMIT:
        raise ValueError("Prompt plus generated context must fit 1..64")
    prompt_ids=ids.copy();outdir=Path(outdir);ckpt=Checkpoint(directory)
    if simulator:run=CachedExecution(simulator,outdir,compact=True,prefetch=prefetch,packed_w12=packed_w12)
    else:outdir.mkdir(parents=True,exist_ok=False);run=CachedSoftware()
    outdir=outdir.resolve()
    cache=[[] for _ in range(L)];fpc=[[] for _ in range(L)]
    report=dict(model=MODEL_ID,model_sha256=MODEL_SHA,revision=REVISION,
                scope="Held-out prompt; frozen offline calibration; "+("actual numerical RTL" if simulator else "software integer oracle"),
                calibration_sha256=digest(Path(calibration).read_bytes()),prompt=prompt,
                prompt_tokens=prompt_ids,tokens=ids,generated_tokens=[],completed_layers=[],vocabulary=[])
    if simulator:report.update(simulator_sha256=run.sim_sha,prefetch=prefetch,packed_w12=packed_w12)
    def save():write_json(outdir/"report.json",report)
    try:
        pos=0
        while pos<len(ids):
            token=ids[pos]
            emb=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
            # Embedding is a known constant parameter; normal input packing.
            fx=frac_for(emb);x=np.asarray(codes(emb,fx),dtype=np.int64)
            fp=emb.copy()
            for i in range(L):
                b=actual_layer(ckpt,i)
                offset=len(run.records) if simulator else 0
                pred=digest(raw(x))
                # No reference input or output is supplied to the runtime block.
                x,fx,cr=block(run,x,fx,None,b,None,i,pos,cache[i],outdir,formats=cal["layers"][i])
                # Reference for evaluation ONLY, after actual integer execution.
                fp=fp_block(fp,b,pos,fpc[i])["output"]
                y=x.astype(float)/2.0**fx
                r=dict(position=pos,layer=i,token_id=token,predecessor_sha256=pred,
                       output_sha256=digest(raw(x)),residual_frac=fx,cache=cr,
                       fp64_cosine=float(np.dot(y,fp)/(np.linalg.norm(y)*np.linalg.norm(fp))),
                       fp64_mae=float(np.mean(abs(y-fp))))
                if simulator:
                    records=run.records[offset:]
                    r.update(exact_integer=True,launches=len(records),
                        cycles=sum(t["cycles"] for t in records),
                        read_bytes=sum(t["read_bytes"] for t in records),
                        write_bytes=sum(t["write_bytes"] for t in records),
                        gemm_dma_overlap=sum(t.get("gemm_dma_overlap",0) for t in records),
                        packed_launches=sum(bool(t.get("packed_w12",False)) for t in records))
                report["completed_layers"].append(r);save()
                print(json.dumps(r),flush=True)
            # Prompt prefill consumes known prompt tokens. Only the last
            # prefill position and subsequent decode produce a new token.
            if pos>=len(prompt_ids)-1:
                if simulator:
                    v=verify_vocab(directory,simulator,outdir,outdir/f"vocab_{pos:02d}",
                                   position=pos,calibrated_frac=cal["final_frac"],prefetch=prefetch,packed_w12=packed_w12)
                    v.pop("chunk_winners",None)
                else:v=software_vocab(ckpt,run,x,fx,fp,cal["final_frac"])
                report["vocabulary"].append(dict(v,position=pos))
                chosen=v["actual_token"];report["generated_tokens"].append(chosen)
                report["generated_text"]=tok.decode(report["generated_tokens"],skip_special_tokens=False)
                if len(report["generated_tokens"])<new_tokens:ids.append(chosen)
                save();print("SELECTED",json.dumps(v),flush=True)
            pos+=1
    finally:ckpt.close()
    return report


def compare(actual,oracle):
    a=json.loads(Path(actual).read_text());b=json.loads(Path(oracle).read_text())
    for k in ("model_sha256","calibration_sha256","prompt_tokens","tokens","generated_tokens"):
        if a[k]!=b[k]:raise ValueError(f"Mismatch {k}")
    expected_positions=len(a["prompt_tokens"])+len(a["generated_tokens"])-1
    if len(a["tokens"])!=expected_positions or a["tokens"]!=a["prompt_tokens"]+a["generated_tokens"][:-1]:
        raise ValueError("Invalid autoregressive input chain")
    if len(a["completed_layers"])!=len(b["completed_layers"]) or len(a["completed_layers"])!=L*expected_positions:
        raise ValueError("Incomplete decoder reports")
    if len(a["vocabulary"])!=len(b["vocabulary"]) or len(a["vocabulary"])!=len(a["generated_tokens"]):
        raise ValueError("Incomplete full-vocabulary selection")
    for i,r in enumerate(a["completed_layers"]):
        if (r["position"],r["layer"],r["token_id"])!=(i//L,i%L,a["tokens"][i//L]):
            raise ValueError("Unexpected layer sequence")
    for i,r in enumerate(a["vocabulary"]):
        if (r["position"],r["actual_token"],r["count"])!=(len(a["prompt_tokens"])-1+i,a["generated_tokens"][i],V):
            raise ValueError("Unexpected vocabulary selection sequence")
    for x,y in zip(a["completed_layers"],b["completed_layers"],strict=True):
        for k in ("position","layer","token_id","predecessor_sha256","output_sha256","residual_frac","cache"):
            if x[k]!=y[k]:raise ValueError(f"Layer mismatch {x['position']}:{x['layer']} {k}")
        if not x["exact_integer"]:raise ValueError("Missing RTL validation")
    for x,y in zip(a["vocabulary"],b["vocabulary"],strict=True):
        for k in ("position","actual_token","actual_score","final_norm_sha256","count"):
            if x[k]!=y[k]:raise ValueError(f"Vocabulary mismatch {k}")
    print(f"Verified {len(a['completed_layers'])} actual residual/cache pairs and {len(a['vocabulary'])} full-vocabulary selections.")
    print("Generated",a["generated_tokens"],repr(a["generated_text"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("calibrate");q.add_argument("checkpoint",type=Path);q.add_argument("output",type=Path)
    q=sub.add_parser("generate");q.add_argument("checkpoint",type=Path);q.add_argument("calibration",type=Path)
    q.add_argument("outdir",type=Path);q.add_argument("--prompt",required=True);q.add_argument("--new-tokens",type=int,default=2)
    q.add_argument("--simulator",type=Path);q.add_argument("--prefetch",action="store_true");q.add_argument("--packed-w12",action="store_true")
    q=sub.add_parser("compare");q.add_argument("actual",type=Path);q.add_argument("oracle",type=Path)
    a=p.parse_args()
    if a.cmd=="calibrate":calibrate(a.checkpoint,a.output)
    elif a.cmd=="generate":generate(a.checkpoint,a.calibration,a.prompt,a.new_tokens,a.outdir,a.simulator,a.prefetch,a.packed_w12)
    else:compare(a.actual,a.oracle)
