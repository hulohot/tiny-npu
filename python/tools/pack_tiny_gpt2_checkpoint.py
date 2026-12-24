"""Local-only tiny-gpt2 checkpoint experiment for the compiled RTL block path.

Use the pinned Flax messagepack file (no pickle or external model code).
No checkpoint weights are vendored; regular CI remains download-free.
Outputs are pre-final-LayerNorm hidden states, NOT token predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from python.tests.generate_packed_fixture import generate, reference
from python.tools.quantize_matrix import quantize_matrix

CHECKPOINT_URL = "https://huggingface.co/sshleifer/tiny-gpt2/resolve/5f91d94/flax_model.msgpack"
CHECKPOINT_SHA256 = "3cd4987249615ca870f2c18e657a62f0962aecad0eac790dd89362227310fd30"


def read_checkpoint(path: Path):
    """Read pinned numeric msgpack extension; never deserialize executable code."""
    import msgpack
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 does not match pinned revision")

    def ext(code, payload):
        if code != 1:
            raise ValueError(f"Unsupported msgpack extension {code}")
        shape,dtype,raw=msgpack.unpackb(payload,raw=True)
        if dtype!=b"float32" or len(shape)>4 or any(type(d) is not int or d<1 for d in shape):
            raise ValueError("Unsupported checkpoint tensor")
        if math.prod(shape)*4!=len(raw):
            raise ValueError("Invalid tensor byte count")
        return np.frombuffer(raw,dtype="<f4").reshape(shape).astype(np.float64)
    root=msgpack.unpackb(data,raw=False,ext_hook=ext)
    return root["transformer"]


def quantize_q4(x):
    return np.clip(np.rint(x*16),-128,127).astype(np.int8)




def qcodes(x):
    return x.astype(int).ravel().tolist()


def float_blocks(x,blocks):
    """Independent full precision reference for the two GPT-2 blocks."""
    def ln(a,g,b):
        return (a-a.mean(-1,keepdims=True))/np.sqrt(a.var(-1,keepdims=True)+1e-5)*g+b
    def project(a,b,k,bias):
        return a@b[k]+b[bias]
    for b in blocks:
        n=ln(x,b["g1"],b["b1"])
        q,k,v=[project(n,b,w,bias).reshape(len(x),2,1).transpose(1,0,2)
               for w,bias in (("wq","bq"),("wk","bk"),("wv","bv"))]
        logits=q@k.transpose(0,2,1)
        logits=np.where(np.triu(np.ones((len(x),len(x)),dtype=bool),k=1),-np.inf,logits)
        e=np.exp(logits-logits.max(-1,keepdims=True))
        p=e/e.sum(-1,keepdims=True)
        context=(p@v).transpose(1,0,2).reshape(len(x),2)
        x=x+project(context,b,"wo","bo")
        n=ln(x,b["g2"],b["b2"])
        f=project(n,b,"w1","bf1")
        f=0.5*f*(1+np.tanh(np.sqrt(2/np.pi)*(f+0.044715*f**3)))
        x=x+project(f,b,"w2","bf2")
    return x


def compile_checkpoint(checkpoint: Path, outdir: Path, token_ids: list[int], residual_frac: int=4, logits: bool=False, ucode_base: int=0xF600, greedy: bool=False, reuse_workspace: bool=False, audit_layers: bool=False, compact_workspace: bool=False):
    if not 1<=len(token_ids)<=16 or any(type(t) is not int or not 0<=t<50257 for t in token_ids):
        raise ValueError("Use 1..16 valid token IDs within the hardware context limit")
    t=read_checkpoint(checkpoint)
    embedded=t["wte"]["embedding"][token_ids]+t["wpe"]["embedding"][:len(token_ids)]
    if residual_frac not in (4,10,11): raise ValueError("residual_frac must be 4, 10 or 11")
    proj_frac=4 if residual_frac==4 else 10
    def quantize(x,frac):
        return np.clip(np.rint(x*2**frac),-128,127).astype(np.int8)
    x_q=quantize(embedded,residual_frac)
    fp_blocks=[]; blocks=[]; stats=[]
    for i in range(2):
        layer=t["h"][str(i)]
        qkv=layer["attn"]["c_attn"]["kernel"].T
        qb=layer["attn"]["c_attn"]["bias"]
        if qkv.shape!=(2,6) or qb.shape!=(6,):
            raise ValueError("Unexpected tiny-gpt2 QKV shape")
        q,k,v=np.split(qkv,3,axis=1)
        bq,bk,bv=np.split(qb,3)
        b={"wq":q,"wk":k,"wv":v,"bq":bq,"bk":bk,"bv":bv,
           "g1":layer["ln_1"]["scale"],"b1":layer["ln_1"]["bias"],
           "g2":layer["ln_2"]["scale"],"b2":layer["ln_2"]["bias"],
           "wo":layer["attn"]["c_proj"]["kernel"].T,"bo":layer["attn"]["c_proj"]["bias"],
           "w1":layer["mlp"]["c_fc"]["kernel"].T,"bf1":layer["mlp"]["c_fc"]["bias"],
           "w2":layer["mlp"]["c_proj"]["kernel"].T,"bf2":layer["mlp"]["c_proj"]["bias"]}
        fp_blocks.append(b)
        block={"weight_scales":{}}
        for name,x in b.items():
            if name.startswith("w"):
                q,pair=quantize_matrix(x)
                block[name]=qcodes(q);block["weight_scales"][name]=pair
                stats.append({"matrix":f"block{i}.{name}","zero_q4":int(np.count_nonzero(quantize_q4(x)==0)),
                              "zero_scaled":int(np.count_nonzero(q==0)),"elements":int(q.size),
                              "weight_scale":math.ldexp(pair[0],-pair[1])})
            else:
                frac=proj_frac if name in ("bq","bk","bv","bf1") else residual_frac if name in ("bo","bf2") else 4
                block[name]=qcodes(quantize(x,frac))
        blocks.append(block)
    spec={"tokens":len(token_ids),"hidden":2,"ffn":8,"heads":2,"input_codes":qcodes(x_q),"blocks":blocks,"residual_frac":residual_frac,"ucode_base":ucode_base}
    if reuse_workspace:
        spec.update(reuse_workspace=True,audit_layers=audit_layers,compact_workspace=compact_workspace)
    elif audit_layers or compact_workspace:
        raise ValueError("audit_layers and compact_workspace require reuse_workspace")
    if greedy and not logits: raise ValueError("greedy mode requires logits projection")
    if logits:
        wte=t["wte"]["embedding"]
        qhead,pair=quantize_matrix(wte)
        spec["lm_head"]={"vocab":len(wte),"tile_rows":8192,"weights":qcodes(qhead),"weight_scale":pair,"greedy":greedy,
                         "gamma":qcodes(quantize_q4(t["ln_f"]["scale"])),"beta":qcodes(quantize_q4(t["ln_f"]["bias"]))}
    generate(outdir,spec)
    golden,output=reference(spec)
    if logits:
        logit_codes=output
        output=golden[f"block{len(blocks)-1}.output"]
    floating=float_blocks(embedded,fp_blocks)
    dequant=output.astype(np.float64)/2**residual_frac
    report={"checkpoint_url":CHECKPOINT_URL,"sha256":CHECKPOINT_SHA256,"token_ids":token_ids,
            "matrix_quantization":stats,"input_mae":float(np.mean(np.abs(embedded-x_q.astype(float)/2**residual_frac))),
            "residual_frac":residual_frac,"input_saturated_codes":int(np.count_nonzero((np.rint(embedded*2**residual_frac)>127)|(np.rint(embedded*2**residual_frac)<-128))),
            "pre_final_ln_hidden_mae":float(np.mean(np.abs(floating-dequant))),
            "pre_final_ln_hidden_max_abs_error":float(np.max(np.abs(floating-dequant))),
            "quantized_hidden_nonzero_codes":int(np.count_nonzero(output)),
            "quantized_hidden_changed_codes":int(np.count_nonzero(output!=x_q)),
            "float_hidden_changed_mae":float(np.mean(np.abs(floating-embedded))),
            "nonzero_projected_codes":{k:int(np.count_nonzero(v)) for k,v in golden.items()
                                        if k.endswith((".Q",".K",".V",".expand",".contract",".proj"))},
            "note":"Fixed-point activation precision and 2^-16 LN epsilon differ from float; numerical RTL driver checks independent quantized reference, not FP32 equivalence or token generation."}
    if logits:
        last=floating[-1:]
        n=(last-last.mean(-1,keepdims=True))/np.sqrt(last.var(-1,keepdims=True)+1e-5)
        n=n*t["ln_f"]["scale"]+t["ln_f"]["bias"]
        fp_logits=(n@wte.T).ravel()
        scale=math.ldexp(pair[0],-pair[1])/16
        quant_logits=logit_codes.astype(np.float64)*scale
        argmax=int(np.argmax(logit_codes)); fp_argmax=int(np.argmax(fp_logits))
        report["logits"]={"vocab":len(wte),"quantized_reference_argmax":argmax,"fp64_argmax":fp_argmax,
                          "quantized_ties":int(np.count_nonzero(logit_codes==logit_codes[argmax])),
                          "fp64_argmax_in_quantized_tie":bool(logit_codes[fp_argmax]==logit_codes[argmax]),
                          "mae":float(np.mean(np.abs(quant_logits-fp_logits))),
                          "max_abs":float(np.max(np.abs(quant_logits-fp_logits)))}
    (outdir/"checkpoint_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="matrix_quantization"},indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("outdir",type=Path)
    parser.add_argument("--tokens",type=int,nargs="+",default=[15496,995,0])
    parser.add_argument("--residual-frac",type=int,choices=[4,10,11],default=4)
    parser.add_argument("--logits",action="store_true",help="Include final LayerNorm and full-vocabulary raw INT32 projection")
    parser.add_argument("--greedy",action="store_true",help="Return only the hardware-selected token (implies --logits)")
    parser.add_argument("--reuse-workspace",action="store_true")
    parser.add_argument("--audit-layers",action="store_true")
    parser.add_argument("--compact-workspace",action="store_true",help="Reuse matrix and head scratch (requires --reuse-workspace)")
    parser.add_argument("--ucode-base",type=lambda x:int(x,0),default=0xF600)
    args=parser.parse_args()
    compile_checkpoint(args.checkpoint,args.outdir,args.tokens,args.residual_frac,args.logits or args.greedy,args.ucode_base,args.greedy,args.reuse_workspace,args.audit_layers,args.compact_workspace)

if __name__=="__main__":
    main()
