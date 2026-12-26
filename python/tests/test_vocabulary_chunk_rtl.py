"""Staged full 151,936-vocabulary exact signed logits and 32-bit winners."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile
import numpy as np

from python.tools.compile_vocabulary_chunk import (
    compile_vocabulary_chunk, reduce_chunk_winners, reduce_raw_chunks,
)
from python.tests.test_tiled_projection_rtl import rms_ref


def prepare_fixture(path, x, weights, token_start, greedy, tile_rows, gamma=None, memory_word_bytes=32):
    """Prepare actual packed microcode plus independent mathematical checks."""
    w=np.asarray(weights,dtype=np.int8)
    x=np.asarray(x,dtype=np.int8)
    n,k=w.shape
    packed=compile_vocabulary_chunk(x.astype(int).tolist(),w.tobytes(),n,token_start,
                                   greedy=greedy,tile_rows=tile_rows,
                                   rms_gamma=None if gamma is None else np.asarray(gamma).astype(int).tolist(),
                                   memory_word_bytes=memory_word_bytes)
    packed.write(path);layout=packed.manifest
    a=x if gamma is None else rms_ref(x,np.asarray(gamma,dtype=np.int8))
    raw=(w.astype(np.int64)@a.astype(np.int64)).astype("<i4")
    index=int(np.argmax(raw))
    result=struct.pack("<Ii",token_start+index,int(raw[index])) if greedy else raw.tobytes()
    expected={"input":x,"winner" if greedy else "logits":result}
    if gamma is not None:expected.update(gamma=np.asarray(gamma,dtype=np.int8),normalized=a)
    scratch=np.full((layout["tile_rows"],k),0xA5,dtype=np.uint8)
    for start in range(0,n,layout["tile_rows"]):
        nt=min(layout["tile_rows"],n-start)
        scratch[:nt]=w[start:start+nt].view(np.uint8)
    expected["weight_scratch"]=scratch
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    for name,t in layout["tensors"].items():
        val=expected[name] if isinstance(expected[name],bytes) else expected[name].tobytes()
        assert len(val)==t["nbytes"]
        lines.append(f'T {name} {t["sram"]} {val.hex()}')
    for addr,count in layout["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {result.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    return layout,result,raw


def run(path,simulator,*args,**kwargs):
    layout,expected,raw=prepare_fixture(path,*args,**kwargs)
    subprocess.run([simulator,str(path)],cwd=path,check=True)
    actual=(path/"actual_output.bin").read_bytes()
    assert actual==expected
    return (layout["token_start"],layout["outputs"],actual),raw


def test(simulator):
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        # Full Qwen vocabulary without checkpoint weights: every score is
        # negative, and two equal winners occur above the 16-bit boundary
        # in different launches. Small hidden width isolates ID/reduction.
        vocab=151936;k=8;chunk_rows=8192
        x=np.ones(k,dtype=np.int8)
        i=np.arange(vocab,dtype=np.int32)[:,None]
        j=np.arange(k,dtype=np.int32)[None,:]
        w=(-2-((i*17+j*7+i*j)%103)).astype(np.int8)
        w[70000,:]=-1;w[151935,:]=-1
        greedy_chunks=[];raw_chunks=[]
        for start in range(0,vocab,chunk_rows):
            chunk=w[start:start+chunk_rows]
            for greedy in (True,False):
                path=root/f"full_{start}_{greedy}"
                payload,_=run(path,simulator,x,chunk,start,greedy,512)
                (greedy_chunks if greedy else raw_chunks).append(payload)
        expect=(70000,-8)
        assert reduce_chunk_winners(greedy_chunks)==expect
        assert reduce_raw_chunks(raw_chunks)==expect
        raw_actual=b"".join(payload for _,_,payload in raw_chunks)
        assert len(raw_actual)==vocab*4
        assert raw_actual==(w.astype(np.int64)@x.astype(np.int64)).astype("<i4").tobytes()
        # Large-K fallback, final RMS, uneven tile, chunk crossing the
        # 131072 boundary and an equal negative winner across internal tiles.
        x=np.asarray([(i*31)%95-47 for i in range(896)],dtype=np.int8)
        g=np.asarray([16+i%9-4 for i in range(896)],dtype=np.int8)
        normalized=rms_ref(x,g)
        # Weight rows mostly oppose each activation sign: all scores
        # negative. Weak rows tied at indices7 and16 span tokens/tiles.
        strong=np.where(normalized>=0,-8,8).astype(np.int8)
        weak=np.where(normalized>=0,-1,1).astype(np.int8)
        w=np.tile(strong,(17,1));w[7]=weak;w[16]=weak
        start=131065
        greedy_payload,_=run(root/"wide_greedy",simulator,x,w,start,True,6,gamma=g)
        raw_payload,_=run(root/"wide_raw",simulator,x,w,start,False,6,gamma=g)
        assert reduce_chunk_winners([greedy_payload])==reduce_raw_chunks([raw_payload])
        assert reduce_chunk_winners([greedy_payload])[0]==131072
        for changes in ({"token_start":2**32-1},{"ucode_base":0x1000}):
            try:compile_vocabulary_chunk(x.astype(int).tolist(),w.tobytes(),17,**changes)
            except ValueError:pass
            else:raise AssertionError(f"accepted invalid {changes}")
        for bad in ([(0,1,struct.pack("<Ii",2,0))],[(0,1,struct.pack("<Ii",0,0)),(2,1,struct.pack("<Ii",2,1))]):
            try:reduce_chunk_winners(bad)
            except ValueError:pass
            else:raise AssertionError("accepted invalid winner chunks")
    print("PASS: 151,936 exact signed raw logits and matching uint32 greedy reduction; K896 crossing 131072")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path)
    test(str(p.parse_args().simulator.resolve(strict=True)))
