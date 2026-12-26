"""Software-only exact integer contract for a two-position Qwen2 fixture."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np

from python.tools.analyze_qwen_precision_contract import Software
from python.tools.rtl_qwen_precision_cached import fp_block, block
from python.tools.rtl_qwen_precision_pos0 import raw, digest
from python.tools.verify_qwen_precision_rmsnorm import frac_for, codes
from python.tools.verify_qwen_projection import Checkpoint, MODEL_ID, MODEL_SHA, REVISION, TOKEN, D, V, L
from python.tools.verify_qwen_block import actual_layer
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.analyze_qwen_precision import weight_quant
from python.tests.test_precision_softmax_rtl import golden


class CachedSoftware(Software):
    def projection_codes(self,name,x,wc,mult,shift):
        x,wc=np.asarray(x,dtype=np.int64),np.asarray(wc,dtype=np.int64)
        if min(x)<-32768 or max(x)>32639 or wc.min()<-32768 or wc.max()>32639:
            raise ValueError(f"{name}: outside balanced range")
        if not 1<=mult<=255 or not 0<=shift<=47:raise ValueError(f"{name}: invalid scale")
        a=(wc@x)*mult
        if shift:a=(a+(1<<(shift-1)))>>shift
        return np.clip(a,-32768,32767)

    def softmax(self,name,x,fx):
        return np.asarray(golden(x.tolist(),fx,1,0,False),dtype=np.int64)


def evaluate(directory,outdir,layers):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=False)
    ckpt=Checkpoint(directory);sw=CachedSoftware()
    fpc=[[] for _ in range(layers)];cache=[[] for _ in range(layers)]
    rs=[]
    try:
        for position,token in enumerate((TOKEN,32)):
            fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=token)
            fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64)
            for layer in range(layers):
                b=actual_layer(ckpt,layer);g=fp_block(fp,b,position,fpc[layer])
                pred=digest(raw(x))
                x,fx,cr=block(sw,x,fx,fp,b,g,layer,position,cache[layer],outdir)
                fp=g["output"];y=x.astype(float)/2.0**fx
                r=dict(position=position,layer=layer,token_id=token,predecessor_sha256=pred,
                       output_sha256=digest(raw(x)),cache=cr,residual_frac=fx,
                       fp64_cosine=float(np.dot(y,fp)/(np.linalg.norm(y)*np.linalg.norm(fp))),
                       fp64_mae=float(np.mean(abs(y-fp))))
                rs.append(r)
                print(json.dumps(r),flush=True)
                (outdir/"report.json").write_text(json.dumps(dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,
                    tokens=[TOKEN,32],scope="Software-only exact integer contract; not RTL, fixed two-token calibrated fixture.",
                    completed_layers=rs),indent=2)+"\n")
            if layers==L:
                gamma=ckpt.tensor("model.norm.weight",(D,))
                fp_norm=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
                ff=frac_for(fp_norm);qnorm=sw.rms("final",x,fx,gamma,ff)
                batch=8192
                peak=max(float(abs(embedding_rows(ckpt,a,min(a+batch,V))).max()) for a in range(0,V,batch))
                _,(m,s)=weight_quant(np.asarray([peak]),12);factor=math.ldexp(m,-s)
                fp_scores=[];q_scores=[]
                for a in range(0,V,batch):
                    w=embedding_rows(ckpt,a,min(a+batch,V))
                    q=np.clip(np.rint(w/factor),-2047,2047).astype(np.int64)
                    fp_scores.append(w@fp_norm);q_scores.append(q@qnorm)
                p=np.concatenate(fp_scores);q=np.concatenate(q_scores);t=int(q.argmax())
                vr=dict(position=position,fp_argmax=int(p.argmax()),int_argmax=t,
                       fp_rank=int(np.count_nonzero(p>p[t]))+1,cosine=float(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q))))
                (outdir/f"vocab_{position}.json").write_text(json.dumps(vr,indent=2)+"\n")
                print(json.dumps(vr),flush=True)
    finally:ckpt.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("output_dir",type=Path)
    p.add_argument("--layers",type=int,default=1,choices=range(1,L+1))
    a=p.parse_args();evaluate(a.checkpoint_dir,a.output_dir,a.layers)
