"""Actual isolated real Qwen2 projection/selection comparison.

FP64 prepares diagnostic activation inputs; actual isolated RTL computes
all signed integer projections. Equal-clock cycle measurements only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from python.tools.verify_qwen_projection import Checkpoint, D, V, MODEL_SHA
from python.tools.verify_qwen_block import actual_layer
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.rtl_qwen_precision_pos0 import Execution, raw, digest
from python.tools.verify_qwen_precision_rmsnorm import frac_for, codes
from python.tools.rtl_qwen_precision_cached import fp_block
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tests.test_precision_vocabulary_rtl import run as vocab_run


def bench(directory, simulator, outdir):
    simulator=Path(simulator).resolve(strict=True)
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=False)
    ck=Checkpoint(directory);result=[]
    old=os.environ.get("TINY_NPU_STREAM_READS")
    try:
        b=actual_layer(ck,0)
        x=ck.tensor("model.embed_tokens.weight",(V,D),row=785)
        g=fp_block(x,b,0,[])
        cases=[("q_projection",g["rms1"],b["wq"][:512]),("down_projection",g["gated"],b["w2"][:192])]
        for name,a,w in cases:
            fx=frac_for(a);xc=np.asarray(codes(a,fx),dtype=np.int64);fy=frac_for(w@a)
            for stream in (False,True):
                reports={}
                for fast in (False,True):
                    if stream:os.environ["TINY_NPU_STREAM_READS"]="1"
                    else:os.environ.pop("TINY_NPU_STREAM_READS",None)
                    r=Execution(simulator,outdir/f"{name}-{stream}-{fast}",compact=True,prefetch=fast)
                    y=r.projection(name,xc,fx,w,fy,12)
                    reports["prefetch" if fast else "serial"]=dict(cycles=sum(t["cycles"] for t in r.records),
                        read_bytes=sum(t["read_bytes"] for t in r.records),write_bytes=sum(t["write_bytes"] for t in r.records),
                        overlap=sum(t.get("gemm_dma_overlap",0) for t in r.records),output_sha256=digest(raw(y)))
                s,f=reports["serial"],reports["prefetch"]
                assert s["output_sha256"]==f["output_sha256"] and s["read_bytes"]==f["read_bytes"] and f["cycles"]<s["cycles"]
                row=dict(name=name,k=len(a),rows=len(w),stream=stream,comparison=reports,reduction=1-f["cycles"]/s["cycles"])
                print("REAL_PREFETCH",json.dumps(row),flush=True);result.append(row)
        # 1024 real tied embedding rows; same globally scaled quantized
        # matrix and input bytes; an isolated chunk, not full vocabulary.
        os.environ.pop("TINY_NPU_STREAM_READS",None)
        a=g["output"];gamma=ck.tensor("model.norm.weight",(D,))
        a=a/np.sqrt(np.mean(a*a)+1e-6)*gamma
        act=np.asarray(codes(a,frac_for(a)),dtype=np.int64)
        start=32768;w=embedding_rows(ck,start,start+1024)
        wc,_=weight_quant(w,12);reports={}
        for fast in (False,True):
            p=outdir/f"vocab-{fast}"
            record,_=vocab_run(p,str(simulator),act,wc.astype(np.int64),start,32,32,True,prefetch=fast,ucode_base=0xf000 if fast else 0xc000)
            text=(p/"rtl.log").read_text()
            cycles=int(re.search(r"program finished execution in (\d+) cycles",text)[1])
            overlap=re.search(r"PROFILE overlap gemm_dma=(\d+)",text)
            traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",text)
            reports["prefetch" if fast else "serial"]=dict(cycles=cycles,overlap=int(overlap[1]) if overlap else 0,
                read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),output_sha256=digest(record[2]))
        s,f=reports["serial"],reports["prefetch"]
        assert s["output_sha256"]==f["output_sha256"] and s["read_bytes"]==f["read_bytes"] and f["cycles"]<s["cycles"]
        row=dict(name="vocabulary_chunk",k=D,rows=1024,stream=False,comparison=reports,reduction=1-f["cycles"]/s["cycles"])
        print("REAL_PREFETCH",json.dumps(row),flush=True);result.append(row)
        with simulator.open("rb") as f:sim_sha=hashlib.file_digest(f,"sha256").hexdigest()
        report=dict(model_sha256=MODEL_SHA,token_id=785,layer=0,simulator_sha256=sim_sha,
                    scope="Actual isolated Qwen2 projection numerical RTL, FP64 input prepared (not end-to-end)",results=result)
        (outdir/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    finally:
        ck.close()
        if old is None:os.environ.pop("TINY_NPU_STREAM_READS",None)
        else:os.environ["TINY_NPU_STREAM_READS"]=old


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","simulator","output"):p.add_argument(k,type=Path)
    a=p.parse_args();bench(a.checkpoint,a.simulator,a.output)
