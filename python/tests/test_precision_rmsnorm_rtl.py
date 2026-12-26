"""Independent exact integer RMS16 reference and SRAM-backed packed tests."""
from pathlib import Path
import argparse, math, subprocess, tempfile, struct
import numpy as np
from python.tools.compile_precision_rmsnorm import compile_precision_rmsnorm


def reference(x,gamma,rows,input_frac,gamma_frac,output_frac,epsilon_shift):
    n=len(gamma);out=[]
    for r in range(rows):
        row=x[r*n:(r+1)*n]
        d=math.isqrt((n*sum(v*v for v in row)<<64)+(n*n<<(64+2*input_frac-epsilon_shift)))
        for v,g in zip(row,gamma):
            t=v*g*n
            q,rem=divmod(abs(t)<<(32+output_frac-gamma_frac),d)
            q+=int(rem*2>d or (rem*2==d and q%2))
            out.append(max(-32768,min(32767,-q if t<0 else q)))
    return out


def fixture(path,sim,n,rows,fracs,eps,inside,odd,word_bytes,mode):
    rng=np.random.default_rng(n+rows)
    x=rng.integers(-32768,32768,size=n*rows,dtype=np.int64).tolist()
    g=rng.integers(-32768,32768,size=n,dtype=np.int64).tolist()
    if mode=="extreme":x=[-32768]*(n*rows);g=[-32768,32767]*(n//2)
    elif mode=="zero":x=[0]*(n*rows)
    elif mode=="ties":
        # Exact root when S=0 only produces zero; choose epsilon tiny and
        # a row giving floor-root exactly n*2^32. This tests true ties.
        x=[1]*n;g=[1,3,-1,-3][:n]
    a=compile_precision_rmsnorm(x,g,rows,*fracs,eps,inside,odd,word_bytes)
    a.write(path);m=a.manifest
    y=reference(x,g,rows,*fracs,eps)
    raw=lambda v:struct.pack(f"<{len(v)}h",*v)
    expected={"input":raw(x),"gamma":raw(g),"output":raw(y)}
    if mode=="ties":assert y==[0,2,0,-2],y
    lines=[f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
    for name,t in m["tensors"].items():lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,nbytes in m["loads"]:lines.append(f'R {addr} {nbytes}')
    lines.append(f'O {expected["output"].hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    subprocess.run([sim,str(path)],cwd=path,check=True)
    assert (path/"actual_output.bin").read_bytes()==expected["output"]


def test(sim,word_bytes):
    with tempfile.TemporaryDirectory() as root:
        for i,case in enumerate((
            (896,2,(6,14,12),20,False,False,"random"),
            (1024,1,(-16,-16,16),24,True,True,"extreme"),
            (897,1,(16,16,-16),16,False,True,"random"),
            (17,3,(0,-4,5),20,True,True,"zero"),
            (4,1,(-16,1,0),24,False,True,"ties"),
        )):fixture(Path(root)/str(i),sim,*case[:-1],word_bytes,case[-1])
    for bad in (-17,17):
        try:compile_precision_rmsnorm([1],[1],1,bad,0,0)
        except ValueError:pass
        else:raise AssertionError("invalid fraction accepted")
    print("PASS: exact signed INT16 RMSNorm, full-width, negative frac, odd addresses, in-place, ties")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
