"""Isolated real Qwen2 outlier-sensitive RMSNorm on signed-16 numerical RTL."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

from python.tests.test_precision_rmsnorm_rtl import reference
from python.tools.compile_precision_rmsnorm import compile_precision_rmsnorm
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, TOKEN, V, D
from python.tools.verify_qwen_block import actual_layer, fp_reference


def frac_for(z):
    return min(16, max(-16, math.floor(math.log2(30000 / max(float(abs(z).max()), 1e-12)))))


def codes(z, f):
    q = np.rint(z * 2.0**f)
    if np.any((q < -32768) | (q > 32767)):
        raise ValueError("calibration overflow")
    return q.astype(np.int64).tolist()


def verify(directory, simulator, outdir):
    outdir = Path(outdir).resolve()
    sim = Path(simulator).resolve(strict=True)
    ckpt = Checkpoint(directory)
    try:
        x = ckpt.tensor("model.embed_tokens.weight", (V,D), row=TOKEN)
        for i in range(23):
            b = actual_layer(ckpt, i)
            if i == 22:
                gamma = b["g1"]
                break
            x = fp_reference(x,b)["output"]
    finally:
        ckpt.close()
    fp = x / np.sqrt(np.mean(x*x) + 1e-6) * gamma
    fx, fg, fy = map(frac_for, (x,gamma,fp))
    xc, gc = codes(x,fx), codes(gamma,fg)
    yc = reference(xc,gc,1,fx,fg,fy,20)
    raw = lambda v: np.asarray(v,dtype="<i2").tobytes()
    pack = compile_precision_rmsnorm(xc,gc,1,fx,fg,fy,20,False,True,32)
    outdir.mkdir(parents=True, exist_ok=False)
    pack.write(outdir)
    m = pack.manifest
    expected = dict(input=raw(xc),gamma=raw(gc),output=raw(yc))
    lines = [f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
    for name,t in m["tensors"].items():
        lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in m["loads"]:
        lines.append(f'R {addr} {count}')
    lines.append(f'O {expected["output"].hex()}')
    (outdir/"checks.txt").write_text("\n".join(lines)+"\n")
    with (outdir/"rtl.log").open("w") as log:
        subprocess.run([str(sim),str(outdir)],cwd=outdir,stdout=log,stderr=subprocess.STDOUT,check=True)
    log = (outdir/"rtl.log").read_text()
    actual = (outdir/"actual_output.bin").read_bytes()
    assert actual == expected["output"]
    y = np.frombuffer(actual,dtype="<i2").astype(float) / 2.0**fy
    report = dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token_id=TOKEN,
                  layer=22,scope="Isolated RMSNorm with FP64-prepared real checkpoint activation; not end-to-end RTL.",
                  dimensions=D,fracs=[fx,fg,fy],epsilon_shift=20,input_max=float(abs(x).max()),
                  fp64_cosine=float(np.dot(fp,y)/(np.linalg.norm(fp)*np.linalg.norm(y))),
                  fp64_mean_absolute_error=float(np.mean(abs(fp-y))),fp64_max_absolute_error=float(np.max(abs(fp-y))),
                  cycles=int(re.search(r"program finished execution in (\d+) cycles",log)[1]),
                  exact_integer_output=True,actual_sha256=hashlib.sha256(actual).hexdigest(),
                  log_sha256=hashlib.sha256(log.encode()).hexdigest(),
                  rtl_revision="ba83b6f9035b1d5c624526d5c767ece60a913234")
    (outdir/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint_dir","simulator","outdir"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    verify(a.checkpoint_dir,a.simulator,a.outdir)
