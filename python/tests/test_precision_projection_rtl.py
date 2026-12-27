"""Independent signed INT64 dot and saturated INT16 projection regression."""
from pathlib import Path
import argparse,subprocess,tempfile,re,os,json
import numpy as np
from python.tools.compile_precision_projection import compile_precision_projection,split_codes
from python.tools.compile_block import GUARD, UCODE_BASE


def fixture(path,simulator,k,n,tile,scale,word_bytes,prefetch=False,stream=False,ucode_base=UCODE_BASE):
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
    packed=compile_precision_projection(x.tolist(),w.ravel().tolist(),n,scale,tile,word_bytes,ucode_base,prefetch=prefetch)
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
    if prefetch:
        high=bytearray([GUARD])*(tile*k)
        for start in range(0,n,tile):
            end=min(start+tile,n)
            high[:(end-start)*k]=wi[start:end].astype(np.int8).tobytes()
        expected["weight_scratch_hi"]=bytes(high)
        lines.append("P 1")
    for name,t in a["tensors"].items():
        lines.append(f'T {name} {t["sram"]} {expected[name].hex()}')
    for addr,count in a["loads"]:lines.append(f'R {addr} {count}')
    lines.append(f'O {result.hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    env=dict(os.environ)
    if stream:env["TINY_NPU_STREAM_READS"]="1"
    else:env.pop("TINY_NPU_STREAM_READS",None)
    proc=subprocess.run([simulator,str(path)],cwd=path,check=True,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (path/"rtl.log").write_text(proc.stdout)
    print(proc.stdout,end="")
    cycles=int(re.search(r"program finished execution in (\d+) cycles",proc.stdout)[1])
    overlap=re.search(r"PROFILE overlap gemm_dma=(\d+)",proc.stdout)
    traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",proc.stdout)
    assert (path/"actual_output.bin").read_bytes()==result
    return dict(cycles=cycles,overlap=int(overlap[1]) if overlap else 0,read_bytes=int(traffic[1]),write_bytes=int(traffic[2]))


def test(simulator,word_bytes):
    for v in (-32769,32640,32767):
        try:split_codes([v],1,"bad")
        except ValueError:pass
        else:raise AssertionError("out of range accepted")
    with tempfile.TemporaryDirectory() as root:
        for k,n,tile,scale in ((896,9,4,None),(4864,7,3,None),(896,9,4,[1,8]),(4864,7,3,[3,26])):
            fixture(Path(root)/f'{k}_{scale}',simulator,k,n,tile,scale,word_bytes)
        for k,n,tile in ((896,37,16),(4864,13,3)):
            for stream in (False,True):
                args=(simulator,k,n,tile,[3,26],word_bytes)
                baseline=fixture(Path(root)/f"serial_{k}_{stream}",*args,stream=stream)
                fast=fixture(Path(root)/f"prefetch_{k}_{stream}",*args,prefetch=True,stream=stream)
                assert fast["read_bytes"]==baseline["read_bytes"] and fast["write_bytes"]==baseline["write_bytes"]
                assert fast["cycles"]<baseline["cycles"] and fast["overlap"]>0,(baseline,fast)
                print("PRECISION_PREFETCH",json.dumps(dict(k=k,n=n,tile=tile,stream=stream,serial=baseline,prefetch=fast,
                    reduction=1-fast["cycles"]/baseline["cycles"])))
    print("PASS: exact balanced signed-byte INT64/INT16 projection")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
