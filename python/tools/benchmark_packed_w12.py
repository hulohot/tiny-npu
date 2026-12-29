"""Isolated official Qwen2 W12 transport comparison; no generation claim."""
from pathlib import Path
import argparse,hashlib,json,re
import numpy as np
from python.tools.verify_qwen_projection import Checkpoint,D,V,MODEL_SHA
from python.tools.verify_qwen_block import actual_layer
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.verify_qwen_precision_rmsnorm import frac_for,codes
from python.tools.rtl_qwen_precision_cached import fp_block
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tests.test_precision_vocabulary_rtl import run

def bench(checkpoint,sim,outdir):
    ck=Checkpoint(checkpoint);outdir.mkdir(parents=True,exist_ok=False);sim=str(Path(sim).resolve(strict=True))
    reports=[]
    try:
        block=actual_layer(ck,0)
        x=ck.tensor("model.embed_tokens.weight",(V,D),row=785)
        g=fp_block(x,block,0,[])
        a=g["output"];gamma=ck.tensor("model.norm.weight",(D,))
        a=a/np.sqrt(np.mean(a*a)+1e-6)*gamma
        act=np.asarray(codes(a,frac_for(a)),dtype=np.int64)
        start=32768;w=embedding_rows(ck,start,start+1024)
        # Shared scale over the entire tied vocabulary, scanning bounded chunks.
        maxabs=max(float(abs(embedding_rows(ck,i,min(i+4096,V))).max()) for i in range(0,V,4096))
        _,scale=weight_quant(np.array([maxabs]),12)
        wc=np.clip(np.rint(w/(scale[0]*2.**-scale[1])),-2047,2047).astype(np.int64)
        gate=g["gated"];fx=frac_for(gate);xc=np.asarray(codes(gate,fx),dtype=np.int64)
        allwc,ws=weight_quant(block["w2"],12);w2=allwc[:192].astype(np.int64)
        fy=frac_for(block["w2"][:192]@gate);qscale=(ws[0],ws[1]+fx-fy)
        for name,xx,ww,base_token,tile,scale_out,bases in (
            ("tied_vocab",act,wc,start,32,None,(0xc000,0xf000,0xef00)),
            ("down_projection",xc,w2,0,5,list(qscale),(0xc000,0xe800,0xe800)),
        ):
            rec={};payloads=[]
            for mode,base in zip(("serial","prefetch","packed_w12"),bases):
                path=outdir/f"{name}-{mode}"
                record,_=run(path,sim,xx,ww,base_token,tile,32,name=="tied_vocab",
                    prefetch=mode=="prefetch",ucode_base=base,packed_w12=mode=="packed_w12",weight_scale=scale_out)
                payloads.append(record[2]);log=(path/"rtl.log").read_text()
                traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
                overlap=re.search(r"PROFILE overlap gemm_dma=(\d+)",log)
                rec[mode]=dict(cycles=int(re.search(r"program finished execution in (\d+) cycles",log)[1]),
                    read_bytes=int(traffic[1]),write_bytes=int(traffic[2]),overlap=int(overlap[1]) if overlap else 0,
                    output_sha256=hashlib.sha256(record[2]).hexdigest())
            assert payloads[0]==payloads[1]==payloads[2]
            row=dict(name=name,k=len(xx),n=len(ww),tile=tile,comparison=rec);reports.append(row)
            print("REAL_PACKED_W12",json.dumps(row),flush=True)
        with open(sim,"rb") as f:sim_sha=hashlib.file_digest(f,"sha256").hexdigest()
        (outdir/"report.json").write_text(json.dumps(dict(model_sha256=MODEL_SHA,token_id=785,layer=0,
            scope="Isolated real checkpoint projections; FP64 prepared input, actual RTL transport/GEMM/combine",simulator_sha256=sim_sha,results=reports),indent=2)+"\n")
    finally:ck.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint","simulator","outdir"):p.add_argument(arg,type=Path)
    a=p.parse_args();bench(a.checkpoint,a.simulator,a.outdir)
