"""Chunked K GEMV exact full-K accumulation, fallback and winner boundaries."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from python.tests.test_tiled_projection_rtl import fixture
from python.tests.test_vocabulary_chunk_rtl import run
from python.tools.compile_vocabulary_chunk import reduce_chunk_winners, reduce_raw_chunks
from python.tools.compile_projection import compile_projection


def check_saturation(path,simulator,word_bytes):
    k=904
    x=[127]*k
    # Large positive/negative rows and cancellation across K chunks.
    w=np.asarray([[127]*k,[-128]*k,[127]*(k//2)+[-127]*(k-k//2)],dtype=np.int8)
    packed=compile_projection(x,w.astype(int).ravel().tolist(),3,[1,4],tile_rows=3,memory_word_bytes=word_bytes)
    packed.write(path);layout=packed.manifest
    result=bytes([127,128,0])
    expected={"input":np.asarray(x,dtype=np.int8).tobytes(),"weight_scratch":w.tobytes(),"output":result}
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    for name,t in layout["tensors"].items():
        lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,n in layout["loads"]:lines.append(f'R {addr} {n}')
    lines.append(f'O {result.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    subprocess.run([simulator,str(path)],cwd=path,check=True)
    assert (path/"actual_output.bin").read_bytes()==result


def test(simulator,word_bytes):
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        # K904 requires 8-byte alignment fallback on wider words and a
        # short final K chunk. K897 unaligned and N33 deliberately retain
        # the original tiled path; profile validation enforces eligibility.
        for k,n,tile in ((904,17,7),(897,5,3),(896,33,33),(4864,17,6)):
            path=root/f"{k}_{n}"
            fixture(path,k,n,tile,False,True,word_bytes)
            subprocess.run([simulator,str(path)],cwd=path,check=True)
        check_saturation(root/"saturation",simulator,word_bytes)
        # Negative-only scores with equal maxima in separate output tiles,
        # for K4864 and global IDs crossing 131072. Compare exact raw
        # scalar dot products against selection after every K chunk.
        k=4864
        x=np.asarray([(i*31)%95-47 for i in range(k)],dtype=np.int8)
        strong=np.where(x>=0,-8,8).astype(np.int8)
        weak=np.where(x>=0,-1,1).astype(np.int8)
        w=np.tile(strong,(13,1));w[7]=weak;w[12]=weak
        start=131065
        greedy_payload,_=run(root/"negative_greedy",simulator,x,w,start,True,6,memory_word_bytes=word_bytes)
        raw_payload,_=run(root/"negative_raw",simulator,x,w,start,False,6,memory_word_bytes=word_bytes)
        assert reduce_chunk_winners([greedy_payload])==reduce_raw_chunks([raw_payload])
        assert reduce_chunk_winners([greedy_payload])[0]==131072
    print(f"PASS: {word_bytes*8}-bit exact chunked GEMV, tails, saturation, signed/tie selection and fallback")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
