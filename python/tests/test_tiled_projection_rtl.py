"""Real RTL projection at Qwen-sized K/N, independent integer golden."""
import argparse
import math
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from python.tools.compile_projection import compile_projection


def rms_ref(x,g):
    n=len(x)
    root=math.isqrt((n*sum(int(v)**2 for v in x)<<32)+(n*n<<24))
    out=[]
    for a,b in zip(x,g):
        num=int(a)*int(b)*n*(1<<16)
        q,r=divmod(abs(num),root)
        q+=int(2*r>root or (2*r==root and q%2))
        out.append(np.clip(-q if num<0 else q,-128,127))
    return np.asarray(out,dtype=np.int8)


def fixture(path,k,n,tile,normalize,bias,memory_word_bytes=8):
    x=np.asarray([(i*29+3)%256-128 for i in range(k)],dtype=np.int8)
    # Full input range, nontrivial output rows/columns and short final tile.
    i=np.arange(n,dtype=np.int64)[:,None];j=np.arange(k,dtype=np.int64)[None,:]
    w=np.asarray((i*17+j*11+i*j*3)%255-127,dtype=np.int8)
    gamma=np.asarray([127 if i%3==0 else -33 if i%3==1 else 16 for i in range(k)],dtype=np.int8)
    b=np.asarray([(i*43)%47-23 for i in range(n)],dtype=np.int8)
    scale,shift=7,13
    spec=dict(input_codes=x.astype(int).tolist(),weights=w.astype(int).ravel().tolist(),
              outputs=n,tile_rows=tile,weight_scale=[scale,shift],
              rms_gamma=gamma.astype(int).tolist() if normalize else None,
              bias_codes=b.astype(int).tolist() if bias else None,
              memory_word_bytes=memory_word_bytes)
    packed=compile_projection(**spec);packed.write(path);layout=packed.manifest
    a=rms_ref(x,gamma) if normalize else x
    accum=w.astype(np.int64)@a.astype(np.int64)
    y=np.clip((accum*scale+(1<<(shift-1)))>>shift,-128,127).astype(np.int8)
    if bias:y=np.clip(y.astype(np.int16)+b.astype(np.int16),-128,127).astype(np.int8)
    expected={"input":x,"output":y}
    if normalize:expected.update(gamma=gamma,normalized=a)
    if bias:expected["bias"]=b
    scratch=np.full((layout["tile_rows"],k),0xA5,dtype=np.uint8)
    for start in range(0,n,layout["tile_rows"]):
        nt=min(layout["tile_rows"],n-start)
        scratch[:nt]=w[start:start+nt].view(np.uint8)
    expected["weight_scratch"]=scratch
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    for name,t in layout["tensors"].items():
        val=expected[name].tobytes()
        assert len(val)==t["nbytes"]
        lines.append(f'T {name} {t["sram"]} {val.hex()}')
    for addr,count in layout["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {y.tobytes().hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    assert len(set(y.astype(int)))>3, "degenerate projection golden"
    assert layout["workspace_peak_end"]<layout["ucode_base"]
    return spec


def test(simulator,memory_word_bytes):
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        # Exact Qwen2 Q and shared K projection widths, including full-width
        # RMS input and a non-dividing tile size forcing a short tail.
        for k,n,tile,norm,bias in ((896,896,31,True,True),(896,128,17,True,True),
                                   (4864,17,6,False,False)):
            path=root/f"{k}_{n}"
            spec=fixture(path,k,n,tile,norm,bias,memory_word_bytes)
            subprocess.run([simulator,str(path)],cwd=path,check=True)
        for change in ({"tile_rows":65535},{"outputs":0},{"weight_scale":[0,4]},{"rms_gamma":[16]*4864}):
            try:compile_projection(**(spec|change))
            except ValueError:pass
            else:raise AssertionError(f"accepted invalid projection: {change.keys()}")
    print("PASS: DDR-tiled full Qwen Q/K widths and 4864-wide contraction")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("simulator",type=Path)
    p.add_argument("--memory-word-bytes",type=int,default=8)
    a=p.parse_args()
    test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
