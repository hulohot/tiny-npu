"""Launch-by-launch signed-16 Qwen2 position-zero RTL experiment.

The FP64 trace is used ONLY to choose one-fixture binary point scales.
Runtime activation inputs come exclusively from checkpoint embedding or
actual predecessor RTL output bytes. Host performs representation packing,
tile concatenation and position-zero GQA replication; no host arithmetic
substitutes for any implemented numerical kernel. Position zero has one
visible value per KV head so attention probability is exactly one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from python.tools.analyze_qwen_precision import weight_quant
from python.tools.compile_precision_projection import compile_precision_projection
from python.tools.compile_precision_rmsnorm import compile_precision_rmsnorm
from python.tools.compile_precision_vector import compile_precision_vector
from python.tests.test_precision_rmsnorm_rtl import reference as rms_reference
from python.tests.test_precision_vector_rtl import reference as vec_reference
from python.tools.verify_qwen_block import actual_layer, fp_reference
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, TOKEN, D, V, KV, H, L
from python.tools.verify_qwen_precision_rmsnorm import frac_for, codes


def raw(v):
    return np.asarray(v,dtype="<i2").tobytes()


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Execution:
    def __init__(self, simulator, path, resume=False, compact=False, prefetch=False, packed_w12=False):
        if prefetch and packed_w12:raise ValueError("Packed W12 and prefetch are separate modes")
        self.sim = Path(simulator).resolve(strict=True)
        self.path = Path(path).resolve()
        with self.sim.open("rb") as f:
            self.sim_sha=hashlib.file_digest(f,"sha256").hexdigest()
        self.records = []
        self.compact = compact
        self.prefetch = prefetch
        self.packed_w12 = packed_w12
        if resume:
            if not self.path.is_dir():raise ValueError("Resume requires existing run")
            old=json.loads((self.path/"report.json").read_text())
            if old.get("simulator_sha256")!=self.sim_sha:
                raise ValueError("Cannot resume with a different executable")
            all_records=json.loads((self.path/"progress.json").read_text())
            last=len(old["completed_layers"])
            count=sum(r["launches"] for r in old["completed_layers"])
            self.records=all_records[:count]
            if count!=len(self.records):raise ValueError("Incomplete progress manifest")
            for r in self.records:
                at=self.path/r["name"]
                if digest((at/"actual_output.bin").read_bytes())!=r["output_sha256"]:
                    raise ValueError(f"Invalid prior output {r['name']}")
                if digest((at/"rtl.log").read_bytes())!=r["log_sha256"]:
                    raise ValueError(f"Invalid prior log {r['name']}")
            for at in self.path.glob("layer*"):
                if at.is_dir() and at.name[5:7].isdigit() and int(at.name[5:7])>=last and ".incomplete." not in at.name:
                    at.rename(self.path/f"{at.name}.incomplete.{time.time_ns()}")
        else:
            self.path.mkdir(parents=True,exist_ok=False)

    def launch(self, name, packed, expected, output):
        path = self.path/name
        packed.write(path)
        m = packed.manifest
        lines = [f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
        for key,t in m["tensors"].items():
            lines.append(f'T {key} {t["sram"]} {expected[key].hex()}')
        for addr,count in m["loads"]:
            lines.append(f'R {addr} {count}')
        lines.append(f'O {output.hex()}')
        (path/"checks.txt").write_text("\n".join(lines)+"\n")
        with (path/"rtl.log").open("w") as log:
            subprocess.run([str(self.sim),str(path)],cwd=path,stdout=log,stderr=subprocess.STDOUT,check=True)
        text = (path/"rtl.log").read_text()
        actual = (path/"actual_output.bin").read_bytes()
        if actual != output:
            raise RuntimeError(f"RTL output mismatch {name}")
        traffic = re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",text)
        record = dict(name=name,cycles=int(re.search(r"program finished execution in (\d+) cycles",text)[1]),
                      read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                      output_sha256=digest(actual),log_sha256=digest(text.encode()),
                      retained_checks=len(m["tensors"]),output_nbytes=len(actual),packed_w12=bool(m.get("packed_w12",False)))
        overlap=re.search(r"PROFILE overlap gemm_dma=(\d+)",text)
        if overlap:record["gemm_dma_overlap"]=int(overlap[1])
        self.records.append(record)
        (self.path/"progress.json").write_text(json.dumps(self.records,indent=2)+"\n")
        if self.compact:
            # Keep actual outputs, logs and layout; packed inputs (including
            # model weights in DDR/check records) are reconstructible.
            for filename in ("program.bin","sram.bin","ddr.bin","checks.txt"):
                (path/filename).unlink()
        print(f"{name}: {record['cycles']} cycles, verified",flush=True)
        return np.frombuffer(actual,dtype="<i2").astype(np.int64)

    def rms(self,name,x,fx,gamma,fy):
        fg = frac_for(gamma)
        g = codes(gamma,fg)
        x = x.tolist()
        y = rms_reference(x,g,1,fx,fg,fy,20)
        pack = compile_precision_rmsnorm(x,g,1,fx,fg,fy,20,False,False,32)
        return self.launch(name,pack,dict(input=raw(x),gamma=raw(g),output=raw(y)),raw(y))

    def vec(self,name,op,a,b,fa,fb,fy):
        a,b = a.tolist(),None if b is None else b.tolist()
        y = [vec_reference(op,v,w,fa,fb,fy) for v,w in zip(a,b if b is not None else [0]*len(a))]
        pack = compile_precision_vector(op,a,b,fa,fb,fy,memory_word_bytes=32)
        expected = dict(input_a=raw(a),output=raw(y))
        if b is not None:expected["input_b"]=raw(b)
        return self.launch(name,pack,expected,raw(y))

    def projection(self,name,x,fx,w,fy,weight_bits=12):
        """Shared scale, partition output rows only. Full K on chip."""
        wc,pair = weight_quant(w,weight_bits)
        mult,shift = pair
        return self.projection_codes(name,x,wc,mult,shift+fx-fy,packed_w12=self.packed_w12 and weight_bits<=12)

    def projection_codes(self,name,x,wc,mult,shift,*,packed_w12=False):
        """Apply exact four-plane projection to pre-encoded signed operands.

        Unlike model-weight projection this also accepts live integer K/V
        values. Only packing and golden checks run on the host.
        """
        if not 1 <= mult <= 255 or not 0 <= shift <= 47:
            raise ValueError(f"{name}: scale out of range: {mult}, {shift}")
        x = np.asarray(x,dtype=np.int64)
        wc = np.asarray(wc,dtype=np.int64)
        if wc.ndim != 2 or wc.shape[1] != len(x):
            raise ValueError(f"{name}: projection dimensions mismatch")
        if min(x)<-32768 or max(x)>32639 or wc.min()<-32768 or wc.max()>32639:
            raise ValueError(f"{name}: input outside balanced split range")
        xh=(x+128)//256; xl=x-xh*256
        k=len(x); n=len(wc)
        # 48KiB workspace, 16KiB microcode. Keep at least 1KiB
        # for alignment and auxiliary input/output/partial storage.
        ucode=0xc000
        batch=512 if k<=1024 else 192
        chunks=[]
        for start in range(0,n,batch):
            ww=wc[start:start+batch].astype(np.int64)
            nn=len(ww)
            tile=min(32,nn,(ucode-1024-2*k-2*nn)//(k+16))
            if tile<1:raise ValueError("workspace too small")
            # Prefetch keeps two disjoint weight-plane slots. Repartition
            # SRAM to trade microcode for weight residency using measured
            # Qwen dimensions; fall back on other shapes rather than
            # shrinking below a useful tile.
            early=self.prefetch and k in (896,4864)
            base=ucode
            if early:
                base=0xf000 if k==896 else 0xe800
                tile=min(32 if k==896 else 5,nn)
            packed=packed_w12 and k in (896,4864)
            if packed:
                # Two scratch slots and one extra unpack instruction per
                # tile. Use the validated W12 layouts, not the old single slot.
                base=0xef00 if k==896 else 0xe800
                tile=min(32 if k==896 else 5,nn)
            pack=compile_precision_projection(x.tolist(),ww.ravel().tolist(),nn,(mult,shift),tile,32,base,prefetch=early,packed_w12=packed)
            wh=(ww+128)//256; wl=ww-wh*256
            dots=ww@x
            y=dots*mult
            if shift:y=(y+(1<<(shift-1)))>>shift
            y=np.clip(y,-32768,32767).astype("<i2")
            # Final scratch and partial-plane snapshots: previous full tile
            # values remain in unused slots of the last short tile.
            from python.tools.compile_block import GUARD
            guard=GUARD
            planes=np.full((4,tile,4),guard,dtype=np.uint8)
            scratch=bytearray([guard])*(tile*k)
            pvals=(wh@xh,wl@xh,wh@xl,wl@xl)
            for row in range(0,nn,tile):
                end=min(row+tile,nn)
                for i,p in enumerate(pvals):
                    planes[i,:end-row]=p[row:end].astype("<i4").view(np.uint8).reshape(-1,4)
                scratch[:(end-row)*k]=wl[row:end].astype(np.int8).tobytes()
            expected=dict(input_hi=xh.astype(np.int8).tobytes(),input_lo=xl.astype(np.int8).tobytes(),
                          output=y.tobytes(),partials=planes.tobytes(),weight_scratch=bytes(scratch))
            if early or packed:
                high=bytearray([guard])*(tile*k)
                for row in range(0,nn,tile):
                    end=min(row+tile,nn)
                    high[:(end-row)*k]=wh[row:end].astype(np.int8).tobytes()
                expected["weight_scratch_hi"]=bytes(high)
            chunks.append(self.launch(f"{name}_{start:06d}",pack,expected,y.tobytes()))
        return np.concatenate(chunks)


def block(run, x, fx, fp_in, b, fp, index, weight_bits):
    pre=f"layer{index:02d}_"
    # Per-edge fixture calibration only. Head intermediates are maintained
    # at their own scales; large residual outliers retain signed-16 range.
    rf=frac_for(np.concatenate((fp_in,fp["residual1"],fp["output"])))
    if fx!=rf:
        x=run.vec(pre+"residual_input_format","add",x,np.zeros_like(x),fx,0,rf)
    fx=rf
    fa=frac_for(fp["rms1"])
    a=run.rms(pre+"rms1",x,fx,b["g1"],fa)
    values={}
    for label,wkey,bkey in (("Q","wq","bq"),("K","wk","bk"),("V","wv","bv")):
        # Bias addition is numerical RTL, not host computation.
        fy=frac_for(fp[label])
        pf=frac_for(fp[label]-b[bkey]);bf=frac_for(b[bkey])
        proj=run.projection(pre+label+"_proj",a,fa,b[wkey],pf,weight_bits)
        bias=np.asarray(codes(b[bkey],bf),dtype=np.int64)
        z=run.vec(pre+label+"_bias","add",proj,bias,pf,bf,fy)
        values[label]=(z,fy)
    v,vf=values["V"]
    context=np.repeat(v.reshape(KV,D//H),H//KV,axis=0).ravel()
    afout=frac_for(fp["attention_output"])
    attn=run.projection(pre+"attn_out",context,vf,b["wo"],afout,weight_bits)
    r=run.vec(pre+"residual1","add",x,attn,rf,afout,rf)
    fa=frac_for(fp["rms2"])
    a=run.rms(pre+"rms2",r,rf,b["g2"],fa)
    fg,fu,fpd=map(frac_for,(fp["gate"],fp["up"],fp["gated"]))
    gate=run.projection(pre+"gate",a,fa,b["w1"],fg,weight_bits)
    up=run.projection(pre+"up",a,fa,b["w_up"],fu,weight_bits)
    gated=run.vec(pre+"swiglu","swiglu",gate,up,fg,fu,fpd)
    df=frac_for(fp["down"])
    down=run.projection(pre+"down",gated,fpd,b["w2"],df,weight_bits)
    y=run.vec(pre+"residual2","add",r,down,rf,df,rf)
    return y,rf


def verify(directory,simulator,outdir,layers,weight_bits,resume=False):
    ckpt=Checkpoint(directory)
    run=Execution(simulator,outdir,resume)
    try:
        fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64)
        reports=[]
        if resume:
            old=json.loads((run.path/"report.json").read_text())
            if old.get("model_sha256")!=MODEL_SHA or old.get("token_id")!=TOKEN or old.get("weight_bits")!=weight_bits:
                raise ValueError("Resume model or weight format mismatch")
            reports=old["completed_layers"]
            if len(reports)>layers:raise ValueError("Cannot shrink completed run")
        for i in range(layers):
            b=actual_layer(ckpt,i);g=fp_reference(fp,b)
            if i<len(reports):
                xbytes=(run.path/f"layer{i:02d}_residual2"/"actual_output.bin").read_bytes()
                if digest(raw(x))!=reports[i]["predecessor_sha256"] or digest(xbytes)!=reports[i]["output_sha256"]:
                    raise ValueError(f"Invalid chained residual evidence for layer {i}")
                x=np.frombuffer(xbytes,dtype="<i2").astype(np.int64)
                fx=reports[i]["residual_frac"];fp=g["output"]
                continue
            offset=len(run.records)
            predecessor=digest(raw(x))
            x,fx=block(run,x,fx,fp,b,g,i,weight_bits)
            fp=g["output"]
            y=x.astype(float)/2.0**fx
            record=dict(layer=i,predecessor_sha256=predecessor,output_sha256=digest(raw(x)),residual_frac=fx,
                        exact_integer=True,fp64_cosine=float(np.dot(y,fp)/(np.linalg.norm(y)*np.linalg.norm(fp))),
                        fp64_mae=float(np.mean(abs(y-fp))),launches=len(run.records)-offset,
                        cycles=sum(q["cycles"] for q in run.records[offset:]))
            reports.append(record)
            report=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token_id=TOKEN,
                        scope="Real checkpoint, position-zero, separate numerical RTL kernel launches; fixture-only FP64 scale calibration; no nonzero-position attention or full vocabulary.",
                        weight_bits=weight_bits,simulator_sha256=run.sim_sha,completed_layers=reports,total_cycles=sum(q["cycles"] for q in run.records))
            (run.path/"report.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps(record),flush=True)
    finally:
        ckpt.close()


def verify_isolated_swiglu(directory,simulator,outdir):
    """Repeat the real layer-22 isolated gate/up diagnostic."""
    ckpt=Checkpoint(directory)
    try:
        x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        for i in range(23):
            fp=fp_reference(x,actual_layer(ckpt,i));x=fp["output"]
    finally:
        ckpt.close()
    gate,up,y=fp["gate"],fp["up"],fp["gated"]
    fa,fb,fy=map(frac_for,(gate,up,y))
    a,b=[np.asarray(codes(z,f),dtype=np.int64) for z,f in ((gate,fa),(up,fb))]
    exe=Execution(simulator,outdir)
    actual=exe.vec("swiglu22","swiglu",a,b,fa,fb,fy).astype(float)/2.0**fy
    out=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token_id=TOKEN,layer=22,
             scope="Isolated real FP64-prepared gate/up, exact RTL fused SwiGLU; not complete layer",
             fracs=[fa,fb,fy],max_magnitude=float(abs(y).max()),
             fp64_cosine=float(np.dot(actual,y)/(np.linalg.norm(actual)*np.linalg.norm(y))),
             fp64_mae=float(np.mean(abs(actual-y))),fp64_max_error=float(np.max(abs(actual-y))),
             **exe.records[0])
    (exe.path/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint_dir","simulator","outdir"):p.add_argument(key,type=Path)
    p.add_argument("--layers",type=int,default=1,choices=range(1,L+1))
    p.add_argument("--weight-bits",type=int,default=12,choices=(12,))
    p.add_argument("--isolated-swiglu",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.isolated_swiglu:verify_isolated_swiglu(a.checkpoint_dir,a.simulator,a.outdir)
    else:verify(a.checkpoint_dir,a.simulator,a.outdir,a.layers,a.weight_bits,a.resume)
