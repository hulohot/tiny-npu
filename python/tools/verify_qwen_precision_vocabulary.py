"""Full signed-wide vocabulary selection from actual Qwen precision RTL residuals.

The final RMSNorm and each chunk's exact wide-score argmax run on RTL.
The host only parses and compares actual uint32/INT64 winner records across
chunks and independently audits them. FP64 is used for calibration and
quality comparison, never to provide a runtime hidden tensor or score.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np

from python.tools.rtl_qwen_precision_pos0 import Execution, digest
from python.tools.verify_qwen_precision_rmsnorm import frac_for
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.verify_qwen_block import actual_layer,fp_reference
from python.tools.verify_qwen_projection import Checkpoint,MODEL_ID,MODEL_SHA,REVISION,TOKEN,D,V,L


def verify(directory,simulator,layerdir,outdir,start=0,count=V,partial=False,chunk_rows=1024,position=None,calibrated_frac=None,prefetch=False,packed_w12=False):
    from python.tools.compile_precision_vocabulary_chunk import compile_precision_vocabulary_chunk
    from python.tools.compile_block import GUARD
    if prefetch and packed_w12:raise ValueError("Packed W12 and prefetch are separate modes")
    if (prefetch or packed_w12) and not 1<=chunk_rows<=1024:
        raise ValueError("Prefetched vocabulary supports up to 1024 rows per chunk")
    layerdir=Path(layerdir)
    result=json.loads((layerdir/"report.json").read_text())
    if result["model_sha256"]!=MODEL_SHA or not 0<=start<start+count<=V:
        raise ValueError("Invalid checkpoint/vocabulary evidence")
    if position is None:
        if result.get("token_id")!=TOKEN:raise ValueError("Invalid position-zero input")
        layers=result["completed_layers"];token_id=TOKEN;prefix=""
    else:
        tokens=result.get("tokens",[])
        if not 0<=position<len(tokens) or (calibrated_frac is None and tokens[0]!=TOKEN):
            raise ValueError("Invalid cached fixture tokens")
        layers=[r for r in result["completed_layers"] if r["position"]==position]
        token_id=tokens[position];prefix=f"pos{position:02d}_"
        if any(r["token_id"]!=token_id for r in layers):
            raise ValueError("Invalid cached token evidence")
        for i in range(position+1):
            p=[r for r in result["completed_layers"] if r["position"]==i]
            if len(p)!=len(layers) or any(r["layer"]!=j for j,r in enumerate(p)):
                raise ValueError("Cached fixture must contain complete adjacent layer sequences")
    if not layers or any(r["layer"]!=i for i,r in enumerate(layers)):
        raise ValueError("Invalid layer evidence")
    if not partial and (len(layers)!=L or start!=0 or count!=V):
        raise ValueError("Full model needs all layers and all vocabulary entries")
    last=layers[-1]
    final=(layerdir/f"{prefix}layer{last['layer']:02d}_residual2"/"actual_output.bin").read_bytes()
    if len(final)!=2*D or digest(final)!=last["output_sha256"]:
        raise ValueError("Final actual residual mismatch")
    x=np.frombuffer(final,dtype="<i2").astype(np.int64)
    ckpt=Checkpoint(directory);run=Execution(simulator,outdir,compact=calibrated_frac is not None)
    try:
        if position is None:
            fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
            for i in range(len(layers)):
                fp=fp_reference(fp,actual_layer(ckpt,i))["output"]
        else:
            from python.tools.rtl_qwen_precision_cached import fp_block
            fpc=[[] for _ in layers]
            for pos in range(position+1):
                fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=tokens[pos])
                for i in range(len(layers)):
                    fp=fp_block(fp,actual_layer(ckpt,i),pos,fpc[i])["output"]
        gamma=ckpt.tensor("model.norm.weight",(D,))
        fp_norm=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
        frac=frac_for(fp_norm) if calibrated_frac is None else calibrated_frac
        act=run.rms("final_norm",x,last["residual_frac"],gamma,frac)
        # One global tied-embedding scale for comparable exact raw scores.
        peak=max(float(abs(embedding_rows(ckpt,a,min(a+8192,V))).max()) for a in range(0,V,8192))
        _,(mult,shift)=weight_quant(np.asarray([peak]),12)
        scale=math.ldexp(mult,-shift)
        ch=[];fp_chunks=[];int_chunks=[]
        xh=(act+128)//256;xl=act-xh*256
        for a in range(start,start+count,chunk_rows):
            end=min(a+chunk_rows,start+count)
            w=embedding_rows(ckpt,a,end)
            wc=np.clip(np.rint(w/scale),-2047,2047).astype(np.int64)
            n,k=wc.shape;tile=min(32,n);stride=tile*4
            packed=compile_precision_vocabulary_chunk(act.tolist(),wc.ravel().tolist(),n,a,tile,32,0xef00 if packed_w12 else (0xf000 if prefetch else 0xc000),prefetch=prefetch,packed_w12=packed_w12)
            wh=(wc+128)//256;wl=wc-wh*256
            dots=wc@act;i=int(np.argmax(dots))+a
            winner=struct.pack("<Iq",i,int(dots[i-a]))
            planes=np.full((4,tile,4),GUARD,dtype=np.uint8)
            scratch=bytearray([GUARD])*(tile*k)
            pvals=(wh@xh,wl@xh,wh@xl,wl@xl)
            for row in range(0,n,tile):
                stop=min(row+tile,n)
                for k_,p in enumerate(pvals):
                    planes[k_,:stop-row]=p[row:stop].astype("<i4").view(np.uint8).reshape(-1,4)
                scratch[:(stop-row)*k]=wl[row:stop].astype(np.int8).tobytes()
            expected=dict(input_hi=xh.astype(np.int8).tobytes(),input_lo=xl.astype(np.int8).tobytes(),
                          output=winner,partials=planes.tobytes(),weight_scratch=bytes(scratch))
            if prefetch or packed_w12:
                high=bytearray([GUARD])*(tile*k)
                for row in range(0,n,tile):
                    stop=min(row+tile,n)
                    high[:(stop-row)*k]=wh[row:stop].astype(np.int8).tobytes()
                expected["weight_scratch_hi"]=bytes(high)
            name=f"vocab_{a:06d}"
            run.launch(name,packed,expected,winner)
            actual=(run.path/name/"actual_output.bin").read_bytes()
            token,score=struct.unpack("<Iq",actual)
            ch.append(dict(start=a,end=end,token=token,score=score,**run.records[-1]))
            fp_chunks.append(w@fp_norm);int_chunks.append(dots)
            (run.path/"winner_progress.json").write_text(json.dumps(ch,indent=2)+"\n")
        # Only actual on-chip chunk winner records feed this reduction.
        best=max(ch,key=lambda r:(r["score"],-r["token"]))
        p=np.concatenate(fp_chunks);q=np.concatenate(int_chunks)
        selected=best["token"];ref=int(np.argmax(p))+start
        report=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token_id=token_id,
                    scope=("Full held-out prompt token with frozen calibration" if calibrated_frac is not None else ("Full position-zero high-precision token" if position is None else "Full cached fixture token")) if not partial else "Partial isolated vocabulary diagnostic",
                    position=0 if position is None else position,
                    layers=len(layers),weight_scale=[mult,shift],residual_sha256=digest(final),
                    final_norm_sha256=run.records[0]["output_sha256"],activation_frac=frac,
                    start=start,count=count,actual_token=selected,actual_score=best["score"],fp64_token=ref,
                    fp64_rank=int(np.count_nonzero(p>p[selected-start]))+1,
                    logit_cosine=float(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q))),
                    cycles=sum(r["cycles"] for r in run.records),chunk_winners=ch,
                    read_bytes=sum(r["read_bytes"] for r in run.records),
                    write_bytes=sum(r["write_bytes"] for r in run.records),
                    simulator_sha256=run.sim_sha,prefetch=prefetch,packed_w12=packed_w12,
                    gemm_dma_overlap=sum(r.get("gemm_dma_overlap",0) for r in run.records))
        (run.path/"report.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:v for k,v in report.items() if k!="chunk_winners"},indent=2),flush=True)
        return report
    finally:ckpt.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint_dir","simulator","layerdir","outdir"):ap.add_argument(key,type=Path)
    ap.add_argument("--start",type=int,default=0);ap.add_argument("--count",type=int,default=V)
    ap.add_argument("--partial",action="store_true");ap.add_argument("--chunk-rows",type=int,default=1024)
    ap.add_argument("--position",type=int,default=None,help="Use cached-fixture report at this position")
    ap.add_argument("--prefetch",action="store_true");ap.add_argument("--packed-w12",action="store_true")
    a=ap.parse_args()
    verify(a.checkpoint_dir,a.simulator,a.layerdir,a.outdir,a.start,a.count,a.partial,a.chunk_rows,a.position,prefetch=a.prefetch,packed_w12=a.packed_w12)
