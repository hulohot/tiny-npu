"""Exact raw signed INT32 chunked GEMV, width/tails and word alias fallback."""
from pathlib import Path
import argparse,subprocess,tempfile,struct
import numpy as np
from python.tools.compile_block import DDR_BASE,GUARD,OP_LOAD,OP_STORE,OP_GEMM,OP_END,Instruction,PackedProgram
from python.tests.test_vocabulary_chunk_rtl import run


def test_alias(path,sim,word_bytes,overlap):
    # Output ends at A (or overlaps its first four bytes). One tiled output
    # tile reads all A before writing. The new raw path must fall back for
    # physical word sharing or actual overlap, accounting for 4*N bytes.
    k=904;n=3 if overlap else 2
    a=0x118;y=0x110;b=0x2000;base=0xe000
    x=np.asarray([(i*31)%255-127 for i in range(k)],dtype=np.int8)
    w=np.asarray([(i*19)%255-127 for i in range(n*k)],dtype=np.int8).reshape(n,k)
    result=(w.astype(np.int64)@x.astype(np.int64)).astype("<i4").tobytes()
    sram=bytearray(65536);ddr=bytearray([GUARD]);ins=[];loads=[]
    # Initialize all surrounding guards including the deliberately shared
    # A/C boundary (which is not a guard when the spans touch).
    sram[y-1:a+k+1]=bytes([GUARD])*(a+k-y+2)
    sram[b-1:b+n*k+1]=bytes([GUARD])*(n*k+2)
    def load(addr,payload):
        ddr.extend(bytes([GUARD])*((addr-DDR_BASE-len(ddr))&(word_bytes-1)))
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        loads.append([ext,len(payload)])
        ins.append(Instruction(OP_LOAD,dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
    load(a,x.tobytes());load(b,w.tobytes())
    ins.append(Instruction(OP_GEMM,1,dst=y,src0=a,src1=b,m=1,n=n,k=k))
    ddr.append(GUARD);ext=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(4*n+1))
    ins.append(Instruction(OP_STORE,dst=ext&65535,src0=y,m=4*n,imm=ext>>16));ins.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in ins);sram[base:base+len(program)]=program
    PackedProgram(program,bytes(sram),bytes(ddr),{}).write(path)
    expected_a=bytearray(x.tobytes())
    if overlap:expected_a[:4]=result[-4:]
    lines=[f"{DDR_BASE} {ext} {4*n} {len(ins)} {base}",
           f"S activation {a} {expected_a.hex()}",f"S output {y} {result.hex()}",
           f"T weights {b} {w.tobytes().hex()}",f"G {y-1}",f"G {a+k}"]
    lines.extend(f"R {p} {c}" for p,c in loads);lines.append(f"O {result.hex()}")
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    subprocess.run([sim,str(path)],cwd=path,check=True)
    assert (path/"actual_output.bin").read_bytes()==result


def test(sim,word_bytes):
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)
        for k,n,tile in ((896,35,32),(4864,13,6),(904,17,7),(897,5,3),(896,33,33)):
            x=np.asarray([(i*31)%256-128 for i in range(k)],dtype=np.int8)
            w=np.asarray([(i*19)%256-128 for i in range(n*k)],dtype=np.int8).reshape(n,k)
            w[0]=x;w[1]=np.where(x==-128,127,-x);w[2]=0
            payload,raw=run(p/f"{k}_{n}",sim,x,w,0,False,tile,memory_word_bytes=word_bytes)
            assert payload[2]==raw.tobytes()
            assert raw[0]>0 and raw[1]<0 and raw[2]==0
        test_alias(p/"word_alias",sim,word_bytes,False)
        test_alias(p/"span_alias",sim,word_bytes,True)
    print("PASS: exact wide-K raw INT32, tails, negative/zero scores, word and full-span alias fallback")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
