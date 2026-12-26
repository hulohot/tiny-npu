"""Real Qwen2 layer-22 outlier-sensitive high-precision projection fixture.

Software FP64 supplies a single calibrated input vector for this *isolated*
projection test. Actual four INT8 GEMM partials and signed wide combination
execute on RTL, with independently checked raw INT64 and INT16 output.
No claim of complete high-precision Qwen inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from python.tools.compile_precision_projection import compile_precision_projection
from python.tools.compile_block import GUARD
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, REVISION, MODEL_SHA, TOKEN, D, V
from python.tools.verify_qwen_block import actual_layer, fp_reference


def frac_for(z):
    return min(24,math.floor(math.log2(32000/max(float(abs(z).max()),1e-12))))


def signed_codes(z,frac):
    raw=np.rint(z*2.0**frac)
    if np.any((raw < -32768)|(raw > 32639)):
        raise ValueError("Calibration exceeded balanced signed code range")
    return raw.astype(np.int64)


def fixture(path,simulator,x,w,scale,tile=6):
    n,k=w.shape
    raw=w@x
    if scale is None:expected_bytes=raw.astype("<i8").tobytes()
    else:
        mult,shift=scale
        val=raw*mult
        if shift:val=(val+(1<<(shift-1)))>>shift
        expected_bytes=np.clip(val,-32768,32767).astype("<i2").tobytes()
    packed=compile_precision_projection(x.tolist(),w.ravel().tolist(),n,scale,tile,32)
    packed.write(path);layout=packed.manifest
    xh=(x+128)//256;xl=x-xh*256
    wh=(w+128)//256;wl=w-wh*256
    planes=np.full((4,tile,4),GUARD,dtype=np.uint8)
    scratch=bytearray([GUARD])*(tile*k)
    for start in range(0,n,tile):
        end=min(start+tile,n)
        for p,values in enumerate((wh@xh,wl@xh,wh@xl,wl@xl)):
            planes[p,:end-start]=values[start:end].astype("<i4").view(np.uint8).reshape(-1,4)
        scratch[:(end-start)*k]=wl[start:end].astype(np.int8).tobytes()
    expected=dict(input_hi=xh.astype(np.int8).tobytes(),input_lo=xl.astype(np.int8).tobytes(),
                  output=expected_bytes,partials=planes.tobytes(),weight_scratch=bytes(scratch))
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    for name,t in layout["tensors"].items():
        lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in layout["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {expected_bytes.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    with (path/"rtl.log").open("w") as log:
        r=subprocess.run([str(simulator),str(path)],cwd=path,stdout=log,stderr=subprocess.STDOUT)
    log=(path/"rtl.log").read_text()
    cyc=re.search(r"program finished execution in (\d+) cycles",log)
    traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
    actual=path/"actual_output.bin"
    if r.returncode or not cyc or not traffic or not actual.is_file() or actual.read_bytes()!=expected_bytes:
        raise RuntimeError(f"Precision projection failed: {path}")
    return dict(cycles=int(cyc[1]),read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                workspace_peak_end=layout["workspace_peak_end"],instructions=layout["instruction_count"],
                actual_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                log_sha256=hashlib.sha256(log.encode()).hexdigest(),scale=scale), actual.read_bytes()


def verify(directory,simulator,outdir):
    simulator=Path(simulator).resolve(strict=True);outdir=Path(outdir).resolve()
    outdir.mkdir(parents=True,exist_ok=False)
    ckpt=Checkpoint(directory)
    try:
        x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        for i in range(23):
            b=actual_layer(ckpt,i);fp=fp_reference(x,b);x=fp["output"]
        # Layer 22 has the large SwiGLU outlier and residual cancellation.
        gate=fp["gated"]
        culprit=int(np.argmax(abs(fp["down"])))
        rows=list(range(16))
        if culprit not in rows:rows.append(culprit)
        else:rows.append(16)
        w=b["w2"][rows]
        fp_dot=w@gate
        inf=frac_for(gate);xc=signed_codes(gate,inf)
        # Scale shared over the entire checkpoint matrix. Weight12 is the
        # promising software-only candidate, not a proven model policy.
        allq,pair=weight_quant(b["w2"],12)
        wc=allq[rows].astype(np.int64)
        weight_factor=math.ldexp(pair[0],-pair[1])
        outf=frac_for(fp_dot)
        scale=[pair[0],pair[1]+inf-outf]
        if not 0<=scale[1]<=47:raise ValueError("Requant shift not representable")
        raw_result,raw=fixture(outdir/"raw",simulator,xc,wc,None)
        quant_result,quant=fixture(outdir/"int16",simulator,xc,wc,scale)
        actual_raw=np.frombuffer(raw,dtype="<i8")
        actual_q=np.frombuffer(quant,dtype="<i2")
        raw_deq=actual_raw.astype(float)*weight_factor/(2.0**inf)
        q_deq=actual_q.astype(float)/(2.0**outf)
        def stats(a):return dict(mae=float(np.mean(abs(a-fp_dot))),max_error=float(np.max(abs(a-fp_dot))),
                                 cosine=float(np.dot(a,fp_dot)/(np.linalg.norm(a)*np.linalg.norm(fp_dot))))
        result=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token=TOKEN,
                     scope="Isolated actual layer22 down projection, host-prepared calibrated FP64 input, not full RTL hidden-state propagation.",
                     layer=22,rows=rows,weight_bits=12,input_frac=inf,output_frac=outf,
                     weight_scale=pair,raw=raw_result,int16=quant_result,
                     raw_fp64=stats(raw_deq),requant_fp64=stats(q_deq),
                     positional_outlier_row=culprit,fp64_outlier=float(fp["down"][culprit]),
                     maxabs_int64=int(np.max(abs(actual_raw))),
                     maxabs_int16=int(np.max(abs(actual_q.astype(np.int64)))))
        (outdir/"precision_projection.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2),flush=True)
        return result
    finally:ckpt.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("checkpoint_dir",type=Path);p.add_argument("simulator",type=Path);p.add_argument("outdir",type=Path)
    a=p.parse_args();verify(a.checkpoint_dir,a.simulator,a.outdir)


if __name__=="__main__":main()
