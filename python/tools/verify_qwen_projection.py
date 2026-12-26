"""Verify real official Qwen2-0.5B layer-0 RMS and Q/K/V projections.

This is an isolated real-weight numerical RTL experiment, not generation.
The checkpoint and input token are pinned. The host quantizes only weights,
bias, gamma and the input embedding; RMS and tiled projections execute in
RTL. Q/K/V use explicit per-projection scaling to avoid Q4 bias clipping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from python.tools.compile_projection import compile_projection
from python.tools.quantize_matrix import quantize_matrix
from python.tests.test_tiled_projection_rtl import rms_ref

MODEL_ID = "Qwen/Qwen2-0.5B"
REVISION = "91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
MODEL_SHA = "9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad"
CONFIG_SHA = "b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef"
D, H, KV, F, L, V = 896, 14, 2, 4864, 24, 151936
TOKEN = 151643


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Checkpoint:
    """Read only named BF16 tensors from the verified safetensors payload."""
    def __init__(self, directory):
        directory = Path(directory)
        if digest(directory / "config.json") != CONFIG_SHA:
            raise ValueError("Unexpected config SHA")
        config = json.loads((directory / "config.json").read_text())
        expected = dict(model_type="qwen2", hidden_size=D, intermediate_size=F,
                        num_attention_heads=H, num_key_value_heads=KV,
                        num_hidden_layers=L, vocab_size=V, rms_norm_eps=1e-6,
                        rope_theta=1000000.0, tie_word_embeddings=True)
        if any(config.get(k) != v for k,v in expected.items()):
            raise ValueError("Unexpected official Qwen2 config")
        path = directory / "model.safetensors"
        if path.stat().st_size != 988097824 or digest(path) != MODEL_SHA:
            raise ValueError("Unexpected checkpoint size/digest")
        self.file = path.open("rb")
        size, = struct.unpack("<Q", self.file.read(8))
        if not 0 < size < (1 << 20):
            raise ValueError("Invalid safetensors header")
        self.header = json.loads(self.file.read(size))
        self.start = 8 + size
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        intervals = []
        for name, meta in self.header.items():
            if name == "__metadata__":
                continue
            a,b = meta["data_offsets"]
            if (meta["dtype"] != "BF16" or not 0 <= a < b <= len(self.mm)-self.start
                    or b-a != 2*math.prod(meta["shape"])):
                raise ValueError(f"Invalid BF16 tensor {name}")
            intervals.append((a,b))
        end = 0
        for a,b in sorted(intervals):
            if a != end:
                raise ValueError("Invalid tensor storage")
            end = b
        if end != len(self.mm)-self.start:
            raise ValueError("Unexpected trailing tensor bytes")

    def close(self):
        self.mm.close()
        self.file.close()

    def tensor(self, name, shape, row=None):
        meta=self.header[name]
        if tuple(meta["shape"]) != shape:
            raise ValueError(f"Unexpected shape {name}")
        a,b=meta["data_offsets"]
        if row is not None:
            if len(shape)!=2 or not 0<=row<shape[0]:
                raise ValueError("Invalid embedding row")
            a+=row*shape[1]*2
            b=a+shape[1]*2
            shape=(shape[1],)
        code=np.frombuffer(self.mm, dtype="<u2", count=(b-a)//2, offset=self.start+a)
        value=(code.astype("<u4")<<16).view("<f4").astype(np.float64).reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {name}")
        return value


def quantize(a, frac):
    scaled=np.rint(a * (2.0 ** frac))
    clipped=int(np.count_nonzero((scaled < -128) | (scaled > 127)))
    return np.clip(scaled,-128,127).astype(np.int8),clipped


def make_fixture(path, x, gamma, weights, bias, out_frac, memory_word_bytes=32):
    # Scaled residual/embedding enters the isolated RMS. Normalized output
    # is always Q4; its amplitude is approximately scale invariant.
    encoded_x,xclip=quantize(x*64,4)
    g,gclip=quantize(gamma,4)
    w,scale=quantize_matrix(weights)
    b,bclip=quantize(bias,out_frac)
    mult,shift=scale
    # Encode the desired signed output scale without changing the GEMM
    # arithmetic: normalized input Q4, output fractional width out_frac.
    adjusted=shift+4-out_frac
    if not 0<=adjusted<=62:
        raise ValueError("Output scale not achievable by existing requantization")
    k=encoded_x.size
    n=weights.shape[0]
    packed=compile_projection(input_codes=encoded_x.astype(int).tolist(),
                              weights=w.astype(int).ravel().tolist(), outputs=n,
                              weight_scale=[mult,adjusted], tile_rows=31,
                              rms_gamma=g.astype(int).tolist(), bias_codes=b.astype(int).tolist(),
                              memory_word_bytes=memory_word_bytes)
    packed.write(path)
    layout=packed.manifest
    # Independent integer RMS and full K dot; never derive the golden from
    # instructions or upload the normalized vector to SRAM.
    a=rms_ref(encoded_x,g)
    sums=w.astype(np.int64)@a.astype(np.int64)
    rounded=(sums*mult+(1<<(adjusted-1)))>>adjusted if adjusted else sums*mult
    prebias=np.clip(rounded,-128,127).astype(np.int16)
    unclipped=prebias+b.astype(np.int16)
    y=np.clip(unclipped,-128,127).astype(np.int8)
    scratch=np.full((layout["tile_rows"],k),0xA5,dtype=np.uint8)
    for start in range(0,n,layout["tile_rows"]):
        nt=min(layout["tile_rows"],n-start)
        scratch[:nt]=w[start:start+nt].view(np.uint8)
    expected=dict(input=encoded_x,gamma=g,normalized=a,output=y,weight_scratch=scratch,bias=b)
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    for name,t in layout["tensors"].items():
        val=expected[name].tobytes()
        if len(val)!=t["nbytes"]:raise ValueError("Golden shape mismatch")
        lines.append(f'T {name} {t["sram"]} {val.hex()}')
    for addr,count in layout["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {y.tobytes().hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    fp_normalized=x/np.sqrt(np.mean(x*x)+1e-6)*gamma
    fp=weights@fp_normalized+bias
    deq=y.astype(np.float64)/(2.0**out_frac)
    denom=np.linalg.norm(deq)*np.linalg.norm(fp)
    return dict(input_width=k,outputs=n,input_power_of_two_scale=64,
                output_frac=out_frac,weight_scale=scale,requant=[mult,adjusted],
                input_nonzero=int(np.count_nonzero(encoded_x)),input_clipped=xclip,
                gamma_clipped=gclip,bias_clipped=bclip,
                prebias_saturated=int(np.count_nonzero((rounded<-128)|(rounded>127))),
                output_saturated=int(np.count_nonzero((unclipped<-128)|(unclipped>127))),
                output_nonzero=int(np.count_nonzero(y)),
                fp64_mae=float(np.mean(abs(deq-fp))),fp64_max_error=float(np.max(abs(deq-fp))),
                fp64_cosine=float(np.dot(deq,fp)/denom) if denom else None,
                fp64_min=float(fp.min()),fp64_max=float(fp.max()),
                fixed_output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                workspace_peak_end=layout["workspace_peak_end"],instruction_count=layout["instruction_count"])


def verify(checkpoint_dir, simulator, outdir, memory_word_bytes=32):
    simulator=Path(simulator).resolve(strict=True);outdir=Path(outdir).resolve()
    outdir.mkdir(parents=True,exist_ok=False)
    ckpt=Checkpoint(checkpoint_dir)
    try:
        x=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        gamma=ckpt.tensor("model.layers.0.input_layernorm.weight",(D,))
        report=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,
                    config_sha256=CONFIG_SHA,input_token=TOKEN,layer=0,
                    memory_word_bytes=memory_word_bytes,
                    scope="Isolated first-layer RMS + full Q/K/V projections; not a full block or Qwen2 generation.",
                    notes="Output scales -1 Q/K and +8 V avoid Q4 bias clipping. These are explicit comparison scales, not a complete mixed-precision model policy. Fixed-point independent golden is exact; FP64 error is separate.",
                    projections={})
        for name,n,out_frac in (("q",D,-1),("k",KV*(D//H),-1),("v",KV*(D//H),8)):
            p=f"model.layers.0.self_attn.{name}_proj."
            w=ckpt.tensor(p+"weight",(n,D));b=ckpt.tensor(p+"bias",(n,))
            directory=outdir/name
            result=make_fixture(directory,x,gamma,w,b,out_frac,memory_word_bytes)
            with (directory/"rtl.log").open("w") as log:
                r=subprocess.run([str(simulator),str(directory)],cwd=directory,stdout=log,stderr=subprocess.STDOUT)
            log=(directory/"rtl.log").read_text()
            cyc=re.search(r"program finished execution in (\d+) cycles",log)
            traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
            if r.returncode or not cyc or not traffic or "DMA and guards" not in log:
                raise RuntimeError(f"RTL verification failed: {directory}")
            result.update(cycles=int(cyc[1]),read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),
                          rtl_log_sha256=digest(directory/"rtl.log"),verified=True)
            report["projections"][name]=result
            print(name,result,flush=True)
        (outdir/"projection_report.json").write_text(json.dumps(report,indent=2)+"\n")
        return report
    finally:
        ckpt.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("simulator",type=Path);p.add_argument("outdir",type=Path)
    p.add_argument("--memory-word-bytes",type=int,choices=(8,16,32),default=32)
    a=p.parse_args();verify(a.checkpoint_dir,a.simulator,a.outdir,a.memory_word_bytes)


if __name__=="__main__":
    main()
