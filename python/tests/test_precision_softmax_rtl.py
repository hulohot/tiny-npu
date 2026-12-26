"""Independent integer Q14 stable softmax fixture."""
import argparse,struct,subprocess,tempfile,random
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction
from python.tools.compile_precision_softmax import compile_precision_softmax,reference_softmax16

with localcontext() as c:
    c.prec=55
    T=[round(Decimal(16777216)*(-Decimal(i)/16).exp()) for i in range(257)]

def golden(x,f,rows,prefix,causal):
    n=len(x)//rows;visible=prefix or n;result=[]
    for r in range(rows):
        v=x[r*n:r*n+visible];mx=max(v);exp=[]
        for a in v:
            q=round(Fraction(mx-a)*Fraction(2)**(8-f))
            if q>=4096:exp.append(0)
            else:
                i,j=divmod(q,16);exp.append(round(Fraction(T[i]*(16-j)+T[i+1]*j,16)))
        result.extend(round(Fraction(e*16384,sum(exp))) for e in exp)
        result.extend([0]*(n-visible))
        if causal:visible=min(visible+1,n)
    return result

def fixture(path,sim,x,f,rows,prefix,causal,alias,odd,word):
    ref=golden(x,f,rows,prefix,causal)
    assert ref==reference_softmax16(x,f,rows,prefix,causal)
    n=len(x)//rows
    assert all(abs(sum(ref[r*n:(r+1)*n])-16384)<=n//2 for r in range(rows))
    p=compile_precision_softmax(x,f,rows,prefix,causal,alias,odd,word);p.write(path);m=p.manifest
    enc=lambda v:struct.pack(f"<{len(v)}h",*v)
    expected={"input":enc(x),"output":enc(ref)}
    lines=[f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
    for name,t in m["tensors"].items():lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in m["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {expected["output"].hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    if sim:
        subprocess.run([sim,str(path)],cwd=path,check=True)
        assert (path/"actual_output.bin").read_bytes()==expected["output"]

def test(sim,word):
    rng=random.Random(17)
    cases=[
        ([-32768],-16,1,0,False,False,False),
        ([-300,-300,-300],8,1,0,False,True,True),
        ([-32768,32767,-32768,32767],-16,1,0,False,False,True),
        ([rng.randint(-32768,32767) for _ in range(128)],16,2,0,False,False,False),
        ([-1000,-300,-200,32767]*4,8,4,1,True,True,True),
        ([-7]*64,0,1,0,False,True,False),
        ([-100,-200,32767,32767],10,1,2,False,False,False)]
    with tempfile.TemporaryDirectory() as root:
        for i,c in enumerate(cases):fixture(Path(root)/str(i),sim,*c,word)
    assert golden([-32768],-16,1,0,False)==[16384]
    print("PASS: independent signed INT16 stable softmax Q14, masks, ties, extrema and guards"+(" and actual RTL" if sim else " (Python only)"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",nargs="?",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)) if a.simulator else None,a.memory_word_bytes)
