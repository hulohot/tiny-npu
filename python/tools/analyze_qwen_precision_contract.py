"""Software-only evaluation of the *exact* signed-16 RTL kernel contract.

This estimates model precision before the expensive numerical RTL replay.
It does not produce verified hardware output. Every arithmetic operation
uses the same independently checked integer kernels and fixed scale policy
as the launch-by-launch numerical verifier.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

from python.tools.rtl_qwen_precision_pos0 import block
from python.tools.verify_qwen_precision_rmsnorm import frac_for,codes
from python.tests.test_precision_rmsnorm_rtl import reference as rms_ref
from python.tests.test_precision_vector_rtl import reference as vec_ref
from python.tools.analyze_qwen_precision import weight_quant
from python.tools.rtl_qwen_pos0 import embedding_rows
from python.tools.verify_qwen_projection import Checkpoint,MODEL_ID,MODEL_SHA,REVISION,TOKEN,D,V,L
from python.tools.verify_qwen_block import actual_layer,fp_reference


class Software:
    def rms(self,name,x,fx,gamma,fy):
        fg=frac_for(gamma)
        return np.asarray(rms_ref(x.tolist(),codes(gamma,fg),1,fx,fg,fy,20),dtype=np.int64)

    def vec(self,name,op,a,b,fa,fb,fy):
        if b is None:b=np.zeros_like(a)
        return np.asarray([vec_ref(op,int(v),int(w),fa,fb,fy) for v,w in zip(a,b)],dtype=np.int64)

    def projection(self,name,x,fx,w,fy,weight_bits=12):
        if np.min(x)<-32768 or np.max(x)>32639:raise ValueError(f"{name}: outside balanced range")
        q,(m,s)=weight_quant(w,weight_bits)
        s+=fx-fy
        if not 0<=s<=47:raise ValueError(f"{name}: invalid shift {s}")
        a=(q.astype(np.int64)@x)*m
        if s:a=(a+(1<<(s-1)))>>s
        return np.clip(a,-32768,32767)


def evaluate(directory, output):
    ckpt=Checkpoint(directory);sw=Software()
    try:
        fp=ckpt.tensor("model.embed_tokens.weight",(V,D),row=TOKEN)
        fx=frac_for(fp);x=np.asarray(codes(fp,fx),dtype=np.int64)
        report=dict(model=MODEL_ID,revision=REVISION,model_sha256=MODEL_SHA,token_id=TOKEN,
                    scope="Software-only exact integer contract evaluation; not actual hardware output, single calibrated position-zero fixture.",layers=[])
        for i in range(L):
            b=actual_layer(ckpt,i);g=fp_reference(fp,b)
            x,fx=block(sw,x,fx,fp,b,g,i,12)
            fp=g["output"];y=x.astype(float)/2.0**fx
            r=dict(layer=i,frac=fx,output_sha256=hashlib.sha256(x.astype("<i2").tobytes()).hexdigest(),cosine=float(np.dot(y,fp)/(np.linalg.norm(y)*np.linalg.norm(fp))),
                   mae=float(np.mean(abs(y-fp))))
            report["layers"].append(r);output.write_text(json.dumps(report,indent=2)+"\n")
            print(r,flush=True)
        gamma=ckpt.tensor("model.norm.weight",(D,))
        fp_norm=fp/np.sqrt(np.mean(fp*fp)+1e-6)*gamma
        ff=frac_for(fp_norm);qnorm=sw.rms("final",x,fx,gamma,ff)
        batch=8192
        peak=max(float(abs(embedding_rows(ckpt,a,min(a+batch,V))).max()) for a in range(0,V,batch))
        _,(m,s)=weight_quant(np.asarray([peak]),12)
        factor=math.ldexp(m,-s)
        fp_scores=[];q_scores=[]
        for a in range(0,V,batch):
            w=embedding_rows(ckpt,a,min(a+batch,V))
            q=np.clip(np.rint(w/factor),-2047,2047).astype(np.int64)
            fp_scores.append(w@fp_norm);q_scores.append(q@qnorm)
        p=np.concatenate(fp_scores);q=np.concatenate(q_scores)
        token=int(q.argmax())
        report["vocabulary"]=dict(fp_argmax=int(p.argmax()),int_argmax=token,
             fp_rank=int(np.count_nonzero(p>p[token]))+1,cosine=float(np.dot(p,q)/(np.linalg.norm(p)*np.linalg.norm(q))))
        output.write_text(json.dumps(report,indent=2)+"\n");print(report["vocabulary"],flush=True)
    finally:ckpt.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("checkpoint_dir",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();evaluate(a.checkpoint_dir,a.output)
