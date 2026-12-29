"""Actual layer-zero text-token and packed head integration diagnostic."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from python.tools.qwen_general import validate_calibration
from python.tools.rtl_qwen_precision_cached import CachedExecution,block
from python.tools.rtl_qwen_precision_pos0 import raw,digest
from python.tools.verify_qwen_precision_rmsnorm import codes,frac_for
from python.tools.verify_qwen_projection import Checkpoint,V,D,MODEL_SHA
from python.tools.verify_qwen_block import actual_layer
from python.tools.verify_qwen_precision_vocabulary import verify as verify_vocab


def verify(directory,simulator,calibration,oracle,outdir):
    cal=json.loads(Path(calibration).read_text());validate_calibration(cal)
    ref=json.loads(Path(oracle).read_text())
    if ref["model_sha256"]!=MODEL_SHA or ref["calibration_sha256"]!=digest(Path(calibration).read_bytes()):
        raise ValueError("Oracle provenance mismatch")
    run=CachedExecution(simulator,outdir,compact=True,packed_w12=True)
    ck=Checkpoint(directory);cache=[];rs=[]
    tokens=ref["tokens"][:2]
    report=dict(scope="Actual layer zero, two supplied prompt tokens and live prior K/V; no full model generation",model_sha256=MODEL_SHA,
                calibration_sha256=ref["calibration_sha256"],simulator_sha256=run.sim_sha,tokens=tokens,completed_layers=rs,packed_w12=True)
    try:
        b=actual_layer(ck,0)
        for pos,token in enumerate(tokens):
            fp=ck.tensor("model.embed_tokens.weight",(V,D),row=token)
            fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64);pred=digest(raw(x))
            n=len(run.records)
            y,fy,cr=block(run,x,fx,None,b,None,0,pos,cache,run.path,formats=cal["layers"][0])
            r=next(v for v in ref["completed_layers"] if v["position"]==pos and v["layer"]==0)
            assert digest(raw(y))==r["output_sha256"] and cr==r["cache"] and fy==r["residual_frac"]
            rec=run.records[n:]
            # Model-weight launches use actual packed transport, while
            # attention score/value projections retain full live K/V codes.
            flags=[t for t in rec if t.get("packed_w12")]
            assert flags and all("head" not in t["name"] for t in flags)
            row=dict(position=pos,layer=0,token_id=token,predecessor_sha256=pred,output_sha256=digest(raw(y)),cache=cr,residual_frac=fy,
                exact_integer=True,cycles=sum(t["cycles"] for t in rec),read_bytes=sum(t["read_bytes"] for t in rec),write_bytes=sum(t["write_bytes"] for t in rec),
                packed_launches=len(flags),total_launches=len(rec))
            rs.append(row);print("VERIFIED_PACKED_LAYER",json.dumps(row),flush=True)
            (run.path/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    finally:ck.close()
    # Same actual block residual, same globally quantized vocabulary slice,
    # compare real packed and baseline winner scores including normalization.
    results={}
    for packed in (False,True):
        result=verify_vocab(directory,simulator,run.path,run.path/f"head_{packed}",start=32768,count=1024,
                            partial=True,position=1,calibrated_frac=cal["final_frac"],packed_w12=packed)
        result.pop("chunk_winners",None);results["packed" if packed else "serial"]=result
    a,b=results["serial"],results["packed"]
    for k in ("actual_token","actual_score","residual_sha256","final_norm_sha256","count"):assert a[k]==b[k]
    assert b["read_bytes"]<a["read_bytes"]
    report["partial_head"]=results
    (run.path/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("VERIFIED_PACKED_HEAD",json.dumps(results),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","simulator","calibration","oracle","output"):p.add_argument(k,type=Path)
    a=p.parse_args();verify(a.checkpoint,a.simulator,a.calibration,a.oracle,a.output)
