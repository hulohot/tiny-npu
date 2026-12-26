"""Independent signed INT64 dot and saturated INT16 projection regression."""
from pathlib import Path
import argparse,subprocess,tempfile
import numpy as np
from python.tools.compile_precision_projection import compile_precision_projection,split_codes
from python.tools.compile_block import GUARD


def fixture(path,simulator,k,n,tile,scale,word_bytes):
    rng=np.random.default_rng(k+n)
    x=rng.integers(-32768,32640,size=k,dtype=np.int64)
    w=rng.integers(-32768,32640,size=(n,k),dtype=np.int64)
    # Full signed range corner and dot products exceeding 32 bits.
    x[:4]=[-32768,32639,-128,128]
    w[0]=x; w[1]=np.where(x==-32768,32639,-x).clip(-32768,32639)
    w[2]=0; w[2,3]=1  # +128: exact +half at shift8
    w[3]=0; w[3,2]=1  # -128: exact -half at shift8
    raw=w@x
    if scale is None:
        result=raw.astype("<i8").tobytes()
    else:
        mul,shift=scale
        scaled=(raw*mul+(1<<(shift-1) if shift else 0))>>shift
        result=np.clip(scaled,-32768,32767).astype("<i2").tobytes()
        if scale == [1,8]:
            assert tuple(np.frombuffer(result,dtype="<i2")[:4]) == (32767,-32768,1,0)
    packed=compile_precision_projection(x.tolist(),w.ravel().tolist(),n,scale,tile,word_bytes)
    packed.write(path); a=packed.manifest
    lines=[f'{a["ddr_base"]} {a["output_ddr"]} {a["output_nbytes"]} {a["instruction_count"]} {a["ucode_base"]}']
    xi=(x+128)//256
    xl=x-xi*256
    wi=(w+128)//256
    wl=w-wi*256
    # Independent partial plane values, including surviving previous-tile
    # slots when the final tile has fewer than tile_rows outputs.
    planes=np.full((4,tile,4),GUARD,dtype=np.uint8)
    for start in range(0,n,tile):
        end=min(start+tile,n)
        for plane,p in enumerate((wi@xi,wl@xi,wi@xl,wl@xl)):
            planes[plane,:end-start]=p[start:end].astype("<i4").view(np.uint8).reshape(-1,4)
    weight_scratch=bytearray([GUARD])*(tile*k)
    for start in range(0,n,tile):
        end=min(start+tile,n)
        weight_scratch[:(end-start)*k]=wl[start:end].astype(np.int8).tobytes()
    expected={"input_hi":xi.astype(np.int8).tobytes(),"input_lo":xl.astype(np.int8).tobytes(),
              "output":result,"partials":planes.tobytes(),"weight_scratch":bytes(weight_scratch)}
    for name,t in a["tensors"].items():
        lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in a["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {result.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    subprocess.run([simulator,str(path)],cwd=path,check=True)
    assert (path/"actual_output.bin").read_bytes()==result


def test(simulator,word_bytes):
    for v in (-32769,32640,32767):
        try:split_codes([v],1,"bad")
        except ValueError:pass
        else:raise AssertionError("out of range accepted")
    with tempfile.TemporaryDirectory() as root:
        for k,n,tile,scale in ((896,9,4,None),(4864,7,3,None),(896,9,4,[1,8]),(4864,7,3,[3,26])):
            fixture(Path(root)/f'{k}_{scale}',simulator,k,n,tile,scale,word_bytes)
    print("PASS: exact balanced signed-byte INT64/INT16 projection")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
