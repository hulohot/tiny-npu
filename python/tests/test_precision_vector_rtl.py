"""Exact integer reference for precision vector and PWL sigmoid contract."""
from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction
import argparse, subprocess, tempfile, struct
import numpy as np
from python.tools.compile_precision_vector import compile_precision_vector

# Independent high precision sigmoid sample generation; not parsed from RTL.
with localcontext() as ctx:
    ctx.prec=50
    TABLE=[int((Decimal(65536)/(1+(-Decimal(i)/16).exp())).to_integral_value()) for i in range(257)]

def sigmoid(a,fa):
    q=round(Fraction(abs(a))*2**8/(2**fa)) if fa>=0 else abs(a)*2**(8-fa)
    if q>=4096:pos=65536
    else:
        i,j=divmod(q,16)
        pos=round(Fraction(TABLE[i]*(16-j)+TABLE[i+1]*j,16))
    return 65536-pos if a<0 else pos


def reference(op,a,b,fa,fb,fy):
    A=Fraction(a)*Fraction(2)**(-fa)
    B=Fraction(b)*Fraction(2)**(-fb)
    if op=="add":v=A+B
    elif op=="mul":v=A*B
    elif op=="silu":v=A*Fraction(sigmoid(a,fa),65536)
    else:v=A*B*Fraction(sigmoid(a,fa),65536)
    return max(-32768,min(32767,round(v*Fraction(2)**fy)))


def fixture(path,sim,op,n,fracs,alias,odd,word_bytes,mode):
    rng=np.random.default_rng(n)
    a=rng.integers(-32768,32768,size=n,dtype=np.int64).tolist()
    b=rng.integers(-32768,32768,size=n,dtype=np.int64).tolist()
    if mode=="ties":
        a=[1,3,-1,-3,32767,-32768,0,1];b=[0,0,0,0,32767,-32768,1,-1]
        n=len(a)
    elif mode=="cancel":
        a=[32767,-32768,32767,-32768];b=[-32767,32767,1,-1];n=len(a)
    elif mode=="multies":
        a=[1,3,-1,-3,32767,-32768];b=[1]*6;n=len(a)
    elif mode=="sigmoid":
        # Dense signed gate values near SiLU knee, tails, extrema and LUT knots.
        a=[(i*13)%8193-4096 for i in range(n)]
        a[:8]=[-32768,32767,-4096,4096,-1,0,1,16]
    packed=compile_precision_vector(op,a,None if op=="silu" else b,*fracs,alias,odd,word_bytes)
    packed.write(path);m=packed.manifest
    y=[reference(op,x,z,*fracs) for x,z in zip(a,b)]
    if mode=="ties" and op=="add":assert y[:6]==[0,2,0,-2,32767,-32768],y
    if mode=="cancel":assert y==[0,-1,32767,-32768],y
    if mode=="multies":assert y[:4]==[0,2,0,-2],y
    raw=lambda v:struct.pack(f"<{len(v)}h",*v)
    expected={"input_a":raw(a),"input_b":raw(b),"output":raw(y)}
    lines=[f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
    for name,t in m["tensors"].items():lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in m["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {expected["output"].hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    subprocess.run([sim,str(path)],cwd=path,check=True)
    assert (path/"actual_output.bin").read_bytes()==expected["output"]


def test(sim,word_bytes):
    with tempfile.TemporaryDirectory() as root:
        for i,case in enumerate((
            ("add",8,(1,0,0),None,False,"ties"),
            ("add",896,(-3,12,5),"a",True,"random"),
            ("add",4,(-16,-16,-16),None,False,"cancel"),
            ("mul",6,(1,0,0),None,False,"multies"),
            ("mul",4864,(12,10,9),"b",True,"random"),
            ("mul",9,(-16,-16,16),None,False,"random"),
            ("silu",896,(8,0,12),"a",True,"sigmoid"),
            ("silu",17,(16,0,16),None,True,"random"),
            ("swiglu",4864,(8,11,9),"a",True,"sigmoid"),
            ("swiglu",17,(-16,-16,16),None,False,"random"),
        )):fixture(Path(root)/str(i),sim,*case[:-1],word_bytes,case[-1])
    # Invalid scales and binary shapes are rejected.
    for bad in (-17,17):
        try:compile_precision_vector("mul",[1],[1],bad,0,0)
        except ValueError:pass
        else:raise AssertionError("invalid frac accepted")
    print("PASS: signed INT16 add/mul/SiLU/fused SwiGLU, exact PWL golden, alias and guards")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
