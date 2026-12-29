"""Exact signed48/64 precision winner across tiling and uint32 ID boundaries."""
from pathlib import Path
import argparse,struct,subprocess,tempfile
import numpy as np
from python.tools.compile_precision_projection import compile_precision_projection
from python.tools.compile_precision_vocabulary_chunk import compile_precision_vocabulary_chunk,reduce_precision_chunk_winners
from python.tools.compile_block import GUARD, UCODE_BASE


def run(path,sim,x,w,start,tile,word_bytes,greedy,prefetch=False,ucode_base=UCODE_BASE,packed_w12=False,weight_scale=None):
    n,k=w.shape
    a=compile_precision_vocabulary_chunk(x.tolist(),w.ravel().tolist(),n,start,tile,word_bytes,ucode_base,prefetch=prefetch,packed_w12=packed_w12) if greedy else compile_precision_projection(x.tolist(),w.ravel().tolist(),n,weight_scale,tile,word_bytes,ucode_base,prefetch=prefetch,packed_w12=packed_w12)
    a.write(path);m=a.manifest
    logits=w@x;local=int(np.argmax(logits))
    if greedy:result=struct.pack("<Iq",start+local,int(logits[local]))
    elif weight_scale is None:result=logits.astype("<i8").tobytes()
    else:
        mul,shift=weight_scale
        result=np.clip((logits*mul+(1<<(shift-1) if shift else 0))>>shift,-32768,32767).astype("<i2").tobytes()
    xi=(x+128)//256;xl=x-xi*256;wi=(w+128)//256;wl=w-wi*256
    planes=np.full((4,tile,4),GUARD,dtype=np.uint8)
    for first in range(0,n,tile):
        end=min(first+tile,n)
        for i,p in enumerate((wi@xi,wl@xi,wi@xl,wl@xl)):
            planes[i,:end-first]=p[first:end].astype("<i4").view(np.uint8).reshape(-1,4)
    scratch=bytearray([GUARD])*(tile*k)
    for first in range(0,n,tile):
        end=min(first+tile,n);scratch[:(end-first)*k]=wl[first:end].astype(np.int8).tobytes()
    expected={"input_hi":xi.astype(np.int8).tobytes(),"input_lo":xl.astype(np.int8).tobytes(),
              "output":result,"partials":planes.tobytes(),"weight_scratch":bytes(scratch)}
    lines=[f'{m["ddr_base"]} {m["output_ddr"]} {m["output_nbytes"]} {m["instruction_count"]} {m["ucode_base"]}']
    if prefetch or packed_w12:
        high=bytearray([GUARD])*(tile*k)
        for first in range(0,n,tile):
            end=min(first+tile,n);high[:(end-first)*k]=wi[first:end].astype(np.int8).tobytes()
        expected["weight_scratch_hi"]=bytes(high)
        if prefetch:lines.append("P 1")
    for name,t in m["tensors"].items():lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in m["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {result.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    proc=subprocess.run([sim,str(path)],cwd=path,check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (path/"rtl.log").write_text(proc.stdout)
    print(proc.stdout,end="")
    actual=(path/"actual_output.bin").read_bytes();assert actual==result
    return (start,n,actual),logits


def test(sim,word_bytes):
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)
        # Entirely negative >INT32-magnitude scores. Two equal maxima in
        # different output tiles and chunks, both beyond 16-bit token IDs.
        k=896;x=np.full(k,32639,dtype=np.int64)
        w=np.full((17,k),-32768,dtype=np.int64);w[7]=-16384;w[16]=-16384
        start=131065;chunks=[]
        for i,(lo,hi) in enumerate(((0,10),(10,17))):
            g,logits=run(p/f"greedy{i}",sim,x,w[lo:hi],start+lo,4,word_bytes,True)
            r,_=run(p/f"raw{i}",sim,x,w[lo:hi],start+lo,4,word_bytes,False)
            assert np.array_equal(np.frombuffer(r[2],dtype="<i8"),logits)
            assert all(logits<-(2**31))
            chunks.append(g)
        assert reduce_precision_chunk_winners(chunks)==(131072,int(w[7]@x))
        # Single launch: tie spans internal tiles; also test highest uint32
        # ID boundary and a positive score that exceeds signed INT32.
        g,_=run(p/"single_tie",sim,x,w,start,6,word_bytes,True)
        assert struct.unpack("<Iq",g[2])==(131072,int(w[7]@x))
        gp,_=run(p/"prefetched_tie",sim,x,w,start,6,word_bytes,True,prefetch=True)
        assert gp==g
        k=4864;x=np.full(k,-32768,dtype=np.int64)
        w=np.full((7,k),32639,dtype=np.int64);w[5]=-32768;w[6]=-32768
        g,logits=run(p/"uint32",sim,x,w,2**32-7,3,word_bytes,True)
        assert struct.unpack("<Iq",g[2])==(2**32-2,int(logits[5]))
        assert logits[5]>2**31
        gp,_=run(p/"prefetched_uint32",sim,x,w,2**32-7,3,word_bytes,True,prefetch=True)
        assert gp==g
        r,_=run(p/"uint32_raw",sim,x,w,2**32-7,3,word_bytes,False)
        assert np.array_equal(np.frombuffer(r[2],dtype="<i8"),logits)
    for start in (-1,2**32-1):
        try:compile_precision_vocabulary_chunk([1]*8,[1]*16,2,start)
        except ValueError:pass
        else:raise AssertionError("invalid token base accepted")
    for chunks in ([(0,1,struct.pack("<Iq",2,0))],[(0,1,struct.pack("<Iq",0,1<<47))],[(0,1,struct.pack("<Iq",0,0)),(2,1,struct.pack("<Iq",2,0))]):
        try:reduce_precision_chunk_winners(chunks)
        except ValueError:pass
        else:raise AssertionError("invalid winner accepted")
    print("PASS: exact signed wide score, 32-bit global ties, raw64 agreement, verified winner reduction")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
