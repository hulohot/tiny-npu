"""Staged, one-token position-zero Qwen2-0.5B numerical RTL experiment.

Every decoder block runs as a full on-chip arithmetic microprogram and
exports an actual verified residual. The host only changes integer storage
formats between launches, never evaluates the next layer for the RTL input.
This is not nonzero-position generation or a production quantization recipe.

The FP64 pass is used exclusively for single-fixture scale calibration and
error comparisons. It never supplies intermediate activations to the RTL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import struct
import time

import numpy as np

from python.tests.test_qwen_block_rtl import prepare_fixture
from python.tools.quantize_matrix import quantize_matrix
from python.tools.verify_qwen_block import actual_layer, fp_reference
from python.tools.verify_qwen_projection import (
    Checkpoint, D, L, V, TOKEN, MODEL_ID, MODEL_SHA, CONFIG_SHA, REVISION,
    quantize,
)


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def choose_frac(maximum, *, lo=-8, hi=10):
    """Power-of-two format with nominal 120-code headroom."""
    return max(lo, min(hi, math.floor(math.log2(120 / max(float(maximum), 1e-12)))))


def calibrate(ckpt, token=TOKEN, strategy="max"):
    """FP64 position-zero pass; only scales and diagnostic references escape."""
    if strategy not in ("max","p99","p999"):
        raise ValueError("Unknown calibration policy")
    x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
    calibration=[]
    for index in range(L):
        layer=actual_layer(ckpt,index)
        fp=fp_reference(x,layer)
        peak=lambda name:float(np.max(np.abs(fp[name])))
        xf=float(np.max(np.abs(x)))
        yf=peak("output")
        # Layer 0 previously validated with residual frac7 (one clipped
        # final code). Later layers include the large residual outlier.
        # One physical int8 residual format throughout each block.
        percentile={"max":100,"p99":99,"p999":99.9}[strategy]
        scale_peak=max(float(np.percentile(abs(z),percentile)) for z in (x,fp["residual1"],fp["output"]))
        residual_frac=7 if index==0 and token==TOKEN else choose_frac(scale_peak,hi=7)
        q_frac=choose_frac(peak("Q")); k_frac=choose_frac(peak("K"))
        v_frac=choose_frac(peak("V"))
        # Q4 SiLU is the present ISA contract; up/gated can use a lower
        # scale when their actual trained FFN has large magnitudes.
        up_frac=choose_frac(max(peak("up"),peak("gated")),hi=4)
        if index==0 and token==TOKEN:
            q_frac=k_frac=-1
            v_frac=8
            up_frac=4
        calibration.append(dict(layer=index,residual_frac=residual_frac,q_frac=q_frac,
                                k_frac=k_frac,v_frac=v_frac,up_frac=up_frac,
                                fp_input_max=xf,fp_output_max=yf,
                                fp_gate_max=peak("gate"),fp_gated_max=peak("gated")))
        x=fp["output"]
        yield calibration[-1], x.copy()


def requant_storage(codes,old_frac,new_frac):
    """Re-encode only the already-produced residual, integer ties-to-even."""
    values=np.asarray(codes,dtype=np.int64)
    shift=new_frac-old_frac
    if shift>=0:
        updated=values*(1<<shift)
    else:
        divisor=1<<(-shift)
        q,r=np.divmod(abs(values),divisor)
        q+=((2*r>divisor)|((2*r==divisor)&((q&1)!=0)))
        updated=np.where(values<0,-q,q)
    clipped=int(np.count_nonzero((updated<-128)|(updated>127)))
    return np.clip(updated,-128,127).astype(np.int8),clipped


def layer_spec(codes, layer, fmt):
    """Quantize weights/bias/gamma and choose encoded GEMM scale pairs."""
    r,q,k,v,u=[fmt[x] for x in ("residual_frac","q_frac","k_frac","v_frac","up_frac")]
    mapping={"wq":(4,q),"wk":(4,k),"wv":(4,v),"wo":(v,r),
             "w1":(4,4),"w_up":(4,u),"w2":(u,r)}
    block={"weight_scales":{}}
    clipping={}
    for name,(inf,outf) in mapping.items():
        w,(mult,shift)=quantize_matrix(layer[name])
        shift+=inf-outf
        if not 0<=shift<=62:raise ValueError(f"{name}: requant not representable")
        block[name]=w.astype(int).ravel().tolist()
        block["weight_scales"][name]=[mult,shift]
    for name,frac in (("g1",4),("g2",4),("bq",q),("bk",k),("bv",v)):
        a,clipping[name]=quantize(layer[name],frac)
        block[name]=a.astype(int).tolist()
    return dict(input_codes=codes.astype(int).tolist(),block=block),clipping


def write_json(path,value):
    """Atomic durable metadata, never treat a partially written report as done."""
    path=Path(path); tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def verify_layers(checkpoint_dir,simulator,outdir,num_layers=L,token=TOKEN,resume=False,strategy="max"):
    if not 1<=num_layers<=L or not 0<=token<V:
        raise ValueError("Invalid layers or token")
    simulator=Path(simulator).resolve(strict=True);outdir=Path(outdir).resolve()
    if resume:
        if not outdir.is_dir():raise ValueError("Resume requires existing directory")
    else:
        outdir.mkdir(parents=True,exist_ok=False)
    ckpt=Checkpoint(checkpoint_dir)
    try:
        calibration=list(calibrate(ckpt,token,strategy))
        formats=[f for f,_ in calibration]
        metadata=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,
                      config_sha256=CONFIG_SHA,token=token,position=0,
                      calibration="Single token FP64 magnitudes for storage scales only. No FP intermediate injected into RTL.",
                      calibration_strategy=strategy,
                      formats=formats)
        calpath=outdir/"calibration.json"
        if resume:
            if json.loads(calpath.read_text())!=metadata:
                raise ValueError("Resume calibration, checkpoint or token mismatch")
        else:write_json(calpath,metadata)
        previous=None;prev_frac=None;reports=[]
        for index in range(num_layers):
            fmt,fp=calibration[index];frac=fmt["residual_frac"]
            at=outdir/f"layer_{index:02d}"
            if index==0:
                embed=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
                codes,storage_clips=quantize(embed,frac)
            else:
                codes,storage_clips=requant_storage(previous,prev_frac,frac)
            inhash=sha(codes.tobytes())
            predecessor=sha(previous.tobytes()) if previous is not None else None
            reportfile=at/"report.json";actualfile=at/"actual_output.bin"
            if resume and reportfile.is_file():
                report=json.loads(reportfile.read_text())
                if (report.get("layer")!=index or report.get("input_sha256")!=inhash or
                    report.get("predecessor_sha256")!=predecessor or report.get("format")!=fmt or
                    not actualfile.is_file() or actualfile.stat().st_size!=D or
                    sha(actualfile.read_bytes())!=report.get("actual_output_sha256")):
                    raise RuntimeError(f"Invalid resume evidence for layer {index}")
                previous=np.frombuffer(actualfile.read_bytes(),dtype=np.int8).copy()
                prev_frac=frac;reports.append(report)
                print(f"Resumed verified layer {index}",flush=True)
                continue
            if at.exists():
                # Never reuse an incomplete layer directory. Keep evidence
                # under an alternate name for diagnosis.
                if not resume:raise ValueError("Unexpected existing layer directory")
                dest=outdir/f"layer_{index:02d}.incomplete.{time.time_ns()}"
                at.rename(dest)
            layer=actual_layer(ckpt,index)
            spec,parameter_clips=layer_spec(codes,layer,fmt)
            layout,golden,expected=prepare_fixture(at,spec)
            start=time.monotonic()
            with (at/"rtl.log").open("w") as log:
                r=subprocess.run([str(simulator),str(at)],cwd=at,stdout=log,stderr=subprocess.STDOUT)
            elapsed=time.monotonic()-start
            log=(at/"rtl.log").read_text();cyc=re.search(r"program finished execution in (\d+) cycles",log)
            traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
            if (r.returncode or not cyc or not traffic or not actualfile.is_file() or
                actualfile.read_bytes()!=expected.tobytes() or
                f"PASS: {len(layout['audits'])} independent DDR layer snapshots and guards" not in log):
                raise RuntimeError(f"RTL layer {index} failed: {at/'rtl.log'}")
            # ONLY use actual generic output bytes for next layer.
            previous=np.frombuffer(actualfile.read_bytes(),dtype=np.int8).copy()
            prev_frac=frac; deq=previous.astype(float)/2.0**frac
            denom=np.linalg.norm(deq)*np.linalg.norm(fp)
            report=dict(layer=index,format=fmt,predecessor_sha256=predecessor,input_sha256=inhash,
                        actual_output_sha256=sha(previous.tobytes()),storage_clipped=storage_clips,
                        parameter_clipped_codes=parameter_clips,input_nonzero=int(np.count_nonzero(codes)),
                        output_nonzero=int(np.count_nonzero(previous)),
                        output_saturated=int(np.count_nonzero((previous==-128)|(previous==127))),
                        fp64_global_cosine=float(np.dot(deq,fp)/denom) if denom else None,
                        fp64_global_mae=float(np.mean(abs(deq-fp))),audits=len(layout["audits"]),
                        cycles=int(cyc[1]),read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                        wall_seconds=elapsed,rtl_log_sha256=sha(log.encode()))
            write_json(reportfile,report);reports.append(report)
            write_json(outdir/"progress.json",dict(**metadata,completed_layers=len(reports),layers=reports,
                       final_residual_frac=frac,total_cycles=sum(p["cycles"] for p in reports)))
            print(f"Layer {index}: verified {report['cycles']} cycles, residual frac {frac}, global FP64 cosine {report['fp64_global_cosine']:.4f}",flush=True)
            # Keep independently validated output, log, layout and report.
            # Full weights and checked payload remain local during execution;
            # callers should not publish fixture DDR images.
        write_json(outdir/"layer_summary.json",dict(**metadata,completed_layers=len(reports),layers=reports,
                   final_residual_frac=prev_frac,total_cycles=sum(p["cycles"] for p in reports)))
        return reports
    finally:ckpt.close()


TOKENIZER_SHA="f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8"


def embedding_rows(ckpt,start,end):
    """Read a verified slice of the tied [vocab, hidden] BF16 matrix."""
    meta=ckpt.header["model.embed_tokens.weight"]
    if tuple(meta["shape"])!=(V,D) or not 0<=start<end<=V:
        raise ValueError("Invalid tied vocabulary interval")
    a,_=meta["data_offsets"]
    raw=np.frombuffer(ckpt.mm,dtype="<u2",count=(end-start)*D,
                      offset=ckpt.start+a+start*D*2)
    val=(raw.astype("<u4")<<16).view("<f4").astype(np.float64).reshape(end-start,D)
    if not np.isfinite(val).all():raise ValueError("Nonfinite vocabulary weights")
    return val


def verify_vocabulary(checkpoint_dir,simulator,layerdir,outdir,*,chunk_rows=4096,
                      start=0,count=V,partial=False,resume=False):
    """Select the actual global token from independently checked RTL chunks.

    Each greedy launch returns the on-chip uint32 global ID and signed int32
    score. The host only compares those actual tuples, not host matrix products.
    A single global weight scale is used across all chunks, including partial
    diagnostic ranges. Full-vocab result requires all 24 actual layer outputs.
    """
    from python.tests.test_vocabulary_chunk_rtl import prepare_fixture as vocab_fixture
    from python.tests.test_tiled_projection_rtl import rms_ref
    from python.tools.compile_vocabulary_chunk import reduce_chunk_winners
    simulator=Path(simulator).resolve(strict=True);layerdir=Path(layerdir).resolve()
    outdir=Path(outdir).resolve()
    summary=json.loads((layerdir/"layer_summary.json").read_text())
    completed=summary["completed_layers"]
    if not 1<=completed<=L or (not partial and (completed!=L or start!=0 or count!=V)):
        raise ValueError("Full-model vocabulary requires 24 layers and all vocabulary entries")
    if not 0<=start<start+count<=V or not 1<=chunk_rows<=8192:
        raise ValueError("Invalid vocabulary range")
    if summary["model_sha256"]!=MODEL_SHA or summary["revision"]!=REVISION:
        raise ValueError("Unverified checkpoint summary")
    actual=(layerdir/f"layer_{completed-1:02d}"/"actual_output.bin").read_bytes()
    if len(actual)!=D or sha(actual)!=summary["layers"][-1]["actual_output_sha256"]:
        raise ValueError("Missing or invalid verified final residual")
    x=np.frombuffer(actual,dtype=np.int8).copy()
    if resume:
        if not outdir.is_dir():raise ValueError("Resume requires an existing vocabulary directory")
    else:outdir.mkdir(parents=True,exist_ok=False)
    ckpt=Checkpoint(checkpoint_dir)
    try:
        gamma=ckpt.tensor("model.norm.weight",(D,))
        g,clips=quantize(gamma,4);normalized=rms_ref(x,g)
        # Compute global quantization scale across tied matrix, not one scale
        # per chunk; otherwise signed raw scores wouldn't be comparable.
        maxabs=0.0
        for a in range(0,V,chunk_rows):
            w=embedding_rows(ckpt,a,min(a+chunk_rows,V))
            maxabs=max(maxabs,float(np.max(abs(w))))
        _,(mult,shift)=quantize_matrix(np.asarray([maxabs]))
        global_scale=math.ldexp(mult,-shift)
        cal=list(calibrate(ckpt,summary["token"],summary.get("calibration_strategy","max")))
        fp=cal[completed-1][1]
        fp_norm=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
        metadata=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,
                      layers=completed,position=0,input_residual_sha256=sha(actual),
                      input_frac=summary["final_residual_frac"],gamma_clipped=clips,
                      common_weight_scale=[mult,shift],start=start,count=count,chunk_rows=chunk_rows,
                      scope="Full position-zero next-token experiment" if not partial else "Isolated partial-vocabulary experiment, not model token generation")
        meta=outdir/"vocab_calibration.json"
        if resume:
            if json.loads(meta.read_text())!=metadata:raise ValueError("Resume metadata mismatch")
        else:write_json(meta,metadata)
        results=[];winners=[];reference_winners=[];fp_logits=[]
        for a in range(start,start+count,chunk_rows):
            end=min(a+chunk_rows,start+count);n=end-a
            w=embedding_rows(ckpt,a,end)
            fp_logits.append(w@fp_norm)
            q=np.clip(np.rint(w/global_scale),-127,127).astype(np.int8)
            directory=outdir/f"vocab_{a:06d}"
            reportpath=directory/"report.json"
            if resume and reportpath.is_file():
                rec=json.loads(reportpath.read_text())
                payload=(directory/"actual_output.bin").read_bytes()
                raw=(q.astype(np.int64)@normalized.astype(np.int64)).astype("<i4")
                i=int(np.argmax(raw));expected=struct.pack("<Ii",a+i,int(raw[i]))
                if payload!=expected or sha(payload)!=rec.get("actual_output_sha256"):
                    raise RuntimeError("Invalid resumed chunk output")
            else:
                if directory.exists():
                    if not resume:raise ValueError("Unexpected vocabulary directory")
                    directory.rename(outdir/f"vocab_{a:06d}.incomplete.{time.time_ns()}")
                _,expected,raw=vocab_fixture(directory,x,q,a,True,32,gamma=g,memory_word_bytes=32)
                with (directory/"rtl.log").open("w") as log:
                    run=subprocess.run([str(simulator),str(directory)],cwd=directory,stdout=log,stderr=subprocess.STDOUT)
                log=(directory/"rtl.log").read_text()
                cyc=re.search(r"program finished execution in (\d+) cycles",log)
                traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
                output=directory/"actual_output.bin"
                if run.returncode or not cyc or not traffic or not output.is_file() or output.read_bytes()!=expected:
                    raise RuntimeError(f"RTL vocabulary chunk failed: {directory}")
                payload=output.read_bytes()
                token,score=struct.unpack("<Ii",payload)
                rec=dict(start=a,count=n,token=token,score=score,cycles=int(cyc[1]),
                         read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                         actual_output_sha256=sha(payload),rtl_log_sha256=sha(log.encode()))
                write_json(reportpath,rec)
                print(f"Vocab {a}..{end}: actual token {token}, score {score}, cycles {rec['cycles']}",flush=True)
            winners.append((a,n,payload));reference_winners.append((a,n,expected));results.append(rec)
            write_json(outdir/"vocab_progress.json",dict(**metadata,chunks=results,completed_rows=end-start))
        token,score=reduce_chunk_winners(winners)
        if (token,score)!=reduce_chunk_winners(reference_winners):
            raise RuntimeError("Global exact argmax disagrees with independent fixed-point reference")
        fp_all=np.concatenate(fp_logits)
        fp_id=start+int(np.argmax(fp_all))
        report=dict(**metadata,chunks=results,actual_token=token,actual_score=score,
                    independent_fixed_point_match=True,fp64_token=fp_id,
                    fp64_match=token==fp_id,fp64_rank_of_actual=int(np.count_nonzero(fp_all>fp_all[token-start]))+1,
                    cycles=sum(r["cycles"] for r in results),read_bytes=sum(r["read_bytes"] for r in results))
        tokenizer_path=Path(checkpoint_dir)/"tokenizer.json"
        if tokenizer_path.is_file() and hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()==TOKENIZER_SHA:
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(tokenizer_path))
            report["decoded_actual_token"]=tok.decode([token],skip_special_tokens=False)
            report["decoded_fp64_token"]=tok.decode([fp_id],skip_special_tokens=False)
        write_json(outdir/"vocabulary_summary.json",report)
        print(json.dumps(report,indent=2),flush=True)
        return report
    finally:ckpt.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("simulator",type=Path);p.add_argument("outdir",type=Path)
    p.add_argument("--layers",type=int,default=L);p.add_argument("--token",type=int,default=TOKEN)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--calibration",choices=("max","p99","p999"),default="max",help="Single-fixture residual scale calibration; p99 can clip outliers and preserve smaller codes")
    p.add_argument("--vocab",action="store_true",help="Run the entire vocabulary after verified layers")
    p.add_argument("--vocab-only",action="store_true",help="Only run vocabulary, reading existing layer summary")
    p.add_argument("--vocab-start",type=int,default=0);p.add_argument("--vocab-count",type=int,default=V)
    p.add_argument("--partial-vocab",action="store_true",help="Explicit diagnostic only, permits incomplete layers or a subset of vocabulary")
    p.add_argument("--vocab-dir",type=Path)
    a=p.parse_args()
    if not a.vocab_only:
        verify_layers(a.checkpoint_dir,a.simulator,a.outdir,a.layers,a.token,a.resume,a.calibration)
    if a.vocab or a.vocab_only:
        directory=a.vocab_dir or (a.outdir/"vocabulary")
        verify_vocabulary(a.checkpoint_dir,a.simulator,a.outdir,directory,
                          start=a.vocab_start,count=a.vocab_count,partial=a.partial_vocab,
                          resume=a.resume and directory.exists())


if __name__=="__main__":
    main()
