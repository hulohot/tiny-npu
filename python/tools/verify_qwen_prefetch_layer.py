"""Verify actual layer zero and live cache over a held-out prompt oracle."""
import argparse
import json
from pathlib import Path

import numpy as np

from python.tools.qwen_general import validate_calibration
from python.tools.rtl_qwen_precision_cached import CachedExecution,block
from python.tools.rtl_qwen_precision_pos0 import raw,digest
from python.tools.verify_qwen_precision_rmsnorm import codes,frac_for
from python.tools.verify_qwen_projection import Checkpoint,V,D,MODEL_SHA
from python.tools.verify_qwen_block import actual_layer


def verify(directory,simulator,calibration,oracle,outdir,prefetch=True):
    cal=json.loads(Path(calibration).read_text());validate_calibration(cal)
    ref=json.loads(Path(oracle).read_text())
    if ref["model_sha256"]!=MODEL_SHA or ref["calibration_sha256"]!=digest(Path(calibration).read_bytes()):
        raise ValueError("Oracle provenance mismatch")
    run=CachedExecution(simulator,outdir,compact=True,prefetch=prefetch)
    ck=Checkpoint(directory);cache=[];rs=[]
    try:
        b=actual_layer(ck,0)
        for pos,token in enumerate(ref["tokens"]):
            fp=ck.tensor("model.embed_tokens.weight",(V,D),row=token)
            fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64)
            n=len(run.records)
            y,fy,cr=block(run,x,fx,None,b,None,0,pos,cache,run.path,formats=cal["layers"][0])
            r=next(v for v in ref["completed_layers"] if v["position"]==pos and v["layer"]==0)
            assert digest(raw(y))==r["output_sha256"] and cr==r["cache"] and fy==r["residual_frac"]
            rec=run.records[n:]
            row=dict(position=pos,token=token,output_sha256=digest(raw(y)),cache=cr,
                     cycles=sum(t["cycles"] for t in rec),read_bytes=sum(t["read_bytes"] for t in rec),
                     write_bytes=sum(t["write_bytes"] for t in rec),gemm_dma_overlap=sum(t.get("gemm_dma_overlap",0) for t in rec))
            rs.append(row);print("VERIFIED_LAYER",json.dumps(row),flush=True)
            (run.path/"report.json").write_text(json.dumps(dict(
                scope="Actual layer zero over oracle-specified tokens, actual cache/residual hashes verified; no full-model generation claim",
                checkpoint_sha256=MODEL_SHA,calibration_sha256=ref["calibration_sha256"],
                simulator_sha256=run.sim_sha,prefetch=prefetch,results=rs),indent=2)+"\n")
    finally:ck.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","simulator","calibration","oracle","output"):p.add_argument(k,type=Path)
    p.add_argument("--serial",action="store_true")
    a=p.parse_args();verify(a.checkpoint,a.simulator,a.calibration,a.oracle,a.output,not a.serial)
