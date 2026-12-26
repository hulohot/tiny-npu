"""Full one-block Qwen-shaped position-zero RTL regression, no host intermediates."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from python.tools.compile_qwen_block import (
    compile_qwen_block, HIDDEN, HEADS, HEAD_WIDTH, KV_HEADS, KV_WIDTH, FFN,
)
from python.tests.test_tiled_projection_rtl import rms_ref, fixture as projection_fixture


def make_spec():
    def weights(n,k,seed):
        i=np.arange(n,dtype=np.int32)[:,None]
        j=np.arange(k,dtype=np.int32)[None,:]
        return ((i*17+j*11+i*j*3+seed*19)%61-30).astype(np.int8).astype(int).ravel().tolist()
    shapes={"wq":(HIDDEN,HIDDEN),"wk":(KV_WIDTH,HIDDEN),"wv":(KV_WIDTH,HIDDEN),
            "wo":(HIDDEN,HIDDEN),"w1":(FFN,HIDDEN),"w_up":(FFN,HIDDEN),"w2":(HIDDEN,FFN)}
    b={key:weights(n,k,seed) for seed,(key,(n,k)) in enumerate(shapes.items(),1)}
    b.update(g1=[16+(i%11)-5 for i in range(HIDDEN)],
             g2=[17+(i%9)-4 for i in range(HIDDEN)],
             bq=[(i*11)%41-20 for i in range(HIDDEN)],
             bk=[(i*13)%43-21 for i in range(KV_WIDTH)],
             bv=[(i*17)%37-18 for i in range(KV_WIDTH)],
             weight_scales={key:[1,7 if key=="w2" else 6] for key in shapes})
    x=[(i*29+7)%95-47 for i in range(HIDDEN)]
    return dict(input_codes=x,block=b)


def reference(input_codes,block):
    """Independent mathematical reference, no inspection of packed ISA."""
    def sat(v):return np.clip(v,-128,127).astype(np.int8)
    golden={}
    def save(name,a):
        v=np.asarray(a,dtype=np.int8)
        golden[name]=v
        return v
    def linear(name,key,a,n,bias=None):
        w=np.asarray(block[key],dtype=np.int8).reshape(n,len(a))
        dot=w.astype(np.int64)@a.astype(np.int64)
        mult,shift=block.get("weight_scales",{}).get(key,(1,4))
        raw=dot*mult
        if shift:raw=(raw+(1<<(shift-1)))>>shift
        z=save(name+"_raw" if bias in block else name,sat(raw))
        if bias in block:z=save(name,sat(z.astype(np.int64)+np.asarray(block[bias],dtype=np.int64)))
        return z
    x=np.asarray(input_codes,dtype=np.int8)
    norm=save("rms1",rms_ref(x,block["g1"]))
    q=linear("Q","wq",norm,HIDDEN,"bq")
    k=linear("K","wk",norm,KV_WIDTH,"bk")
    v=linear("V","wv",norm,KV_WIDTH,"bv")
    # Position 0 => every phase is zero. Independent vectorized GQA:
    # repeat each K/V head for seven query heads, 1 visible key.
    qh=q.reshape(HEADS,HEAD_WIDTH).astype(np.int64)
    kh=np.repeat(k.reshape(KV_HEADS,HEAD_WIDTH),HEADS//KV_HEADS,axis=0).astype(np.int64)
    vh=np.repeat(v.reshape(KV_HEADS,HEAD_WIDTH),HEADS//KV_HEADS,axis=0).astype(np.int64)
    scores=save("attention_logits",sat((np.sum(qh*kh,axis=1)+64)>>7))
    p=save("attention_probs",np.full(HEADS,127,dtype=np.int8))
    context=save("context",sat((vh*p.astype(np.int64)[:,None]*129+8192)>>14).ravel())
    attention=linear("attention_output","wo",context,HIDDEN)
    r=save("residual1",sat(x.astype(np.int64)+attention.astype(np.int64)))
    norm2=save("rms2",rms_ref(r,block["g2"]))
    gate=linear("gate","w1",norm2,FFN)
    up=linear("up","w_up",norm2,FFN)
    silu=save("silu",sat(np.rint(gate.astype(float)/(1+np.exp(-gate.astype(float)/16)))))
    gated=save("gated",sat((silu.astype(np.int64)*up.astype(np.int64)+8)//16))
    down=linear("down","w2",gated,HIDDEN)
    result=save("output",sat(r.astype(np.int64)+down.astype(np.int64)))
    return golden,result


def prepare_fixture(path,spec):
    packed=compile_qwen_block(**spec)
    packed.write(path)
    layout=packed.manifest
    golden,result=reference(spec["input_codes"],spec["block"])
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]} {layout["ucode_base"]}']
    # Audits independently verify every intermediate before workspace reuse.
    for entry in layout["audits"]:
        raw=golden[entry["tensor"]].tobytes()
        assert len(raw)==entry["nbytes"]
        lines.append(f'D {entry["tensor"]} {entry["ddr"]} {raw.hex()}')
    retained={"residual":result,"gamma_bias":np.asarray(spec["block"]["g2"],dtype=np.int8),
              "norm":golden["rms2"],"query_context":golden["context"],
              "key":golden["K"],"value":golden["V"],"projection":golden["down"],
              "gate":golden["gated"],"up":golden["up"],
              "attention_logits":golden["attention_logits"],"attention_probs":golden["attention_probs"]}
    # Reused weight scratch holds the latest partial/full tile over the
    # previous contents. Independently reconstruct the payload schedule
    # from the mathematical layer shapes, not by decoding instructions.
    scratch=np.full(layout["slots"]["weight_scratch"]["nbytes"],0xA5,dtype=np.uint8)
    shapes={"wq":(HIDDEN,HIDDEN),"wk":(KV_WIDTH,HIDDEN),"wv":(KV_WIDTH,HIDDEN),
            "wo":(HIDDEN,HIDDEN),"w1":(FFN,HIDDEN),"w_up":(FFN,HIDDEN),"w2":(HIDDEN,FFN)}
    for key,(n,k) in shapes.items():
        weights=np.asarray(spec["block"][key],dtype=np.int8).reshape(n,k)
        tile=layout["contraction_tile_rows"] if k==FFN else layout["output_tile_rows"]
        for begin in range(0,n,tile):
            payload=weights[begin:begin+tile].ravel().view(np.uint8)
            scratch[:payload.size]=payload
    retained["weight_scratch"]=scratch
    for name,slot in layout["slots"].items():
        raw=retained[name].tobytes()
        assert len(raw)==slot["nbytes"]
        lines.append(f'T {name} {slot["sram"]} {raw.hex()}')
    for addr,n in layout["loads"]:lines.append(f'R {addr} {n}')
    lines.append(f'O {result.tobytes().hex()}')
    (path/"checks.txt").write_text("\n".join(lines)+"\n")
    return layout,golden,result


def test(simulator):
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        path=root/"full_block"
        spec=make_spec()
        layout,golden,result=prepare_fixture(path,spec)
        assert len(set(result.astype(int)))>3 and not np.array_equal(result,np.asarray(spec["input_codes"],dtype=np.int8))
        assert np.count_nonzero(golden["gated"])>0
        assert layout["workspace_peak_end"]<layout["ucode_base"]
        subprocess.run([simulator,str(path)],cwd=path,check=True)
        assert (path/"actual_output.bin").read_bytes()==result.tobytes()
        print("PASS: full one-token Qwen-shaped block and verified actual residual output")
        # Fast separate run proves stale generic output is removed on a
        # subsequent failed verification, without simulating the whole block again.
        path2=root/"handoff_check"
        projection_fixture(path2,8,7,3,False,True,32)
        subprocess.run([simulator,str(path2)],cwd=path2,check=True)
        assert (path2/"actual_output.bin").exists()
        text=(path2/"checks.txt").read_text()
        # Keep a valid fixture but corrupt the independent expected output.
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line.startswith("O "):
                b=bytearray.fromhex(line[2:]);b[0]^=1;lines[i]="O "+b.hex();break
        (path2/"checks.txt").write_text("\n".join(lines)+"\n")
        bad=subprocess.run([simulator,str(path2)],cwd=path2,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert bad.returncode and not (path2/"actual_output.bin").exists() and not (path2/"actual_output.tmp").exists()
        print("PASS: invalid output verification leaves no stale generic output")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path)
    test(str(p.parse_args().simulator.resolve(strict=True)))
