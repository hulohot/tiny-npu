"""Local research-only GPT-2 checkpoint experiment; no bundled model weights.

The pinned PyTorch checkpoint is checked before a weights-only load. Never
execute third-party model code. The actual model is approximated by the
existing Q4 fixed-point ISA, not claimed equivalent to floating point.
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

REVISION="83fd442d0a11fc48b5260867454af209f80465c1"
BASE_URL=f"https://huggingface.co/calum/tinystories-gpt2-3M/resolve/{REVISION}"
HASHES={
    "pytorch_model.bin":"49899a9743c1c887f28aa5dce3b38be8ae2f7f8bf299e094375e0a7a70a49ee0",
    "config.json":"ebf181497029449e55b66521224c55e156da5b265403416d8a56641e0dd1c150",
    "tokenizer.json":"cda20b8ca044949aa07ac4078420c80d1a57139d5f9f33700e46fb2d891e7c66",
}
D,H,F,L,V=64,16,256,8,50257
CONTEXT_LIMIT=8
CACHE_CONTEXT_LIMIT=16

def checked_file(directory: Path,name: str) -> Path:
    p=directory/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=HASHES[name]:
        raise ValueError(f"Unexpected SHA256 for {name}")
    return p

def validate_config(c):
    expected={"model_type":"gpt2","n_embd":D,"n_head":H,"n_layer":L,
              "vocab_size":V,"n_positions":1024,"activation_function":"gelu_new",
              "layer_norm_epsilon":1e-5,"scale_attn_weights":True,
              "scale_attn_by_inverse_layer_idx":False,"reorder_and_upcast_attn":False}
    if any(c.get(k)!=v for k,v in expected.items()) or c.get("n_inner") not in (None,F):
        raise ValueError("Unsupported checkpoint architecture")

def checked_array(state,name,shape):
    a=np.asarray(state[name],dtype=np.float64)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError(f"Unexpected tensor shape or nonfinite tensor: {name}")
    return a

def unpack_block(state,i,d,f):
    """HF GPT2 Conv1D weights are [in,out], no transpose."""
    p=f"transformer.h.{i}."
    def a(k,shape):return checked_array(state,p+k,shape)
    q,k,v=np.split(a("attn.c_attn.weight",(d,3*d)),3,axis=1)
    bq,bk,bv=np.split(a("attn.c_attn.bias",(3*d,)),3)
    return dict(wq=q,wk=k,wv=v,bq=bq,bk=bk,bv=bv,
                g1=a("ln_1.weight",(d,)),b1=a("ln_1.bias",(d,)),
                g2=a("ln_2.weight",(d,)),b2=a("ln_2.bias",(d,)),
                wo=a("attn.c_proj.weight",(d,d)),bo=a("attn.c_proj.bias",(d,)),
                w1=a("mlp.c_fc.weight",(d,f)),bf1=a("mlp.c_fc.bias",(f,)),
                w2=a("mlp.c_proj.weight",(f,d)),bf2=a("mlp.c_proj.bias",(d,)))

def load_model(directory):
    validate_config(json.loads(checked_file(directory,"config.json").read_text()))
    path=checked_file(directory,"pytorch_model.bin")
    import torch
    if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])<(2,6):
        raise RuntimeError("Use PyTorch >=2.6 for weights-only loading")
    raw=torch.load(path,map_location="cpu",weights_only=True)
    # Only numerical arrays are used. Ignore masks and unrelated keys.
    state={k:v.detach().cpu().numpy() for k,v in raw.items() if isinstance(v,torch.Tensor)}
    wte=checked_array(state,"transformer.wte.weight",(V,D))
    if "lm_head.weight" in state and not np.array_equal(wte,checked_array(state,"lm_head.weight",(V,D))):
        raise ValueError("Expected tied language-model head")
    return (wte,checked_array(state,"transformer.wpe.weight",(1024,D)),
            [unpack_block(state,i,D,F) for i in range(L)],
            checked_array(state,"transformer.ln_f.weight",(D,)),
            checked_array(state,"transformer.ln_f.bias",(D,)))

def ln(x,g,b):
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*g+b

def fp_reference(embedded,blocks,heads,wte,g,b):
    """Independent floating-point pre-norm GPT-2 calculation."""
    x=embedded.copy()
    d=x.shape[-1]; h=d//heads
    states=[]
    for layer in blocks:
        n=ln(x,layer["g1"],layer["b1"])
        def project(a,w,bias): return a@layer[w]+layer[bias]
        q,k,v=[project(n,w,bias).reshape(len(x),heads,h).transpose(1,0,2)
               for w,bias in (("wq","bq"),("wk","bk"),("wv","bv"))]
        scores=(q@k.transpose(0,2,1))/math.sqrt(h)
        scores=np.where(np.triu(np.ones((len(x),len(x)),dtype=bool),k=1),-np.inf,scores)
        p=np.exp(scores-scores.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
        context=(p@v).transpose(1,0,2).reshape(len(x),d)
        x=x+project(context,"wo","bo")
        ff=project(ln(x,layer["g2"],layer["b2"]),"w1","bf1")
        ff=0.5*ff*(1+np.tanh(np.sqrt(2/np.pi)*(ff+0.044715*ff**3)))
        x=x+project(ff,"w2","bf2")
        states.append(x.copy())
    return states,(ln(x[-1:],g,b)@wte.T).ravel()

def make_packed_spec(model,tokens,greedy=True,strided_heads=True,cached_context=False,prefetch_vocab=False,align_ddr=None,memory_word_bytes=8):
    if prefetch_vocab and (not greedy or not strided_heads):
        raise ValueError("Vocabulary prefetch requires greedy selection and strided heads")
    if cached_context and not strided_heads:
        raise ValueError("Cached context requires strided head copies")
    limit=(CACHE_CONTEXT_LIMIT if cached_context else CONTEXT_LIMIT) if strided_heads else 2
    if not 1<=len(tokens)<=limit or any(type(t) is not int or not 0<=t<V for t in tokens):
        raise ValueError(f"Use 1..{limit} valid token IDs for the current instruction capacity")
    wte,wpe,blocks,g,b=model
    embedded=wte[tokens]+wpe[:len(tokens)]
    clip_counts={}
    def q4(a,name):
        codes=np.rint(a*16)
        clip_counts[name]=int(np.count_nonzero((codes>127)|(codes< -128)))
        return np.clip(codes,-128,127).astype(np.int8).ravel().astype(int).tolist()
    packed_blocks=[]
    for i,layer in enumerate(blocks):
        block={"weight_scales":{}}
        for name,a in layer.items():
            if name.startswith("w"):
                codes,pair=quantize_matrix(a)
                block[name]=codes.astype(int).ravel().tolist()
                block["weight_scales"][name]=pair
            else:block[name]=q4(a,f"block{i}.{name}")
        packed_blocks.append(block)
    qhead,pair=quantize_matrix(wte)
    spec=dict(tokens=len(tokens),hidden=D,ffn=F,heads=H,blocks=packed_blocks,
              input_codes=q4(embedded,"input"),residual_frac=4,
              ucode_base=(0xa800 if greedy else 0x9c00) if strided_heads else (0x8600 if greedy else 0x7d00),
              strided_heads=strided_heads,
              reuse_workspace=True,compact_workspace=True,audit_layers=True,
              lm_head=dict(vocab=V,tile_rows=512 if greedy else 384,
                           weights=qhead.astype(int).ravel().tolist(),weight_scale=pair,
                           greedy=greedy,gamma=q4(g,"final.gamma"),beta=q4(b,"final.beta")))
    if prefetch_vocab:
        if cached_context: spec["stream_projections"]=True
        spec["ucode_base"]=0x9800
        spec["lm_head"].update(tile_rows=256,prefetch=True)
    if align_ddr is None:align_ddr=prefetch_vocab
    if type(align_ddr) is not bool:raise ValueError("align_ddr must be boolean")
    if align_ddr:spec["align_ddr"]=True
    if memory_word_bytes!=8:spec["memory_word_bytes"]=memory_word_bytes
    states,fp=fp_reference(embedded,blocks,H,wte,g,b)
    golden,raw=reference(spec)
    quant=raw.astype(np.float64)*math.ldexp(pair[0],-pair[1])/16
    top=int(np.argmax(raw));fp_top=int(np.argmax(fp))
    stats=[]
    for i,fp_state in enumerate(states):
        a=golden[f"block{i}.output"]
        deq=a.astype(float)/16
        stats.append(dict(layer=i,mae=float(np.mean(abs(deq-fp_state))),
                          fp_max_abs=float(np.max(abs(fp_state))),
                          saturated_codes=int(np.count_nonzero((a==-128)|(a==127))),
                          values=int(a.size)))
    report=dict(checkpoint=BASE_URL,sha256=HASHES["pytorch_model.bin"],token_ids=tokens,
                residual_frac=4,parameter_clipped_codes=clip_counts,
                layer_residuals=stats,quantized_reference_argmax=top,fp64_argmax=fp_top,
                quantized_ties=int(np.count_nonzero(raw==raw[top])),
                fp64_rank_of_quantized_token=int(np.count_nonzero(fp>fp[top]))+1,
                logits_mae=float(np.mean(abs(quant-fp))),
                logits_max_error=float(np.max(abs(quant-fp))),
                quantized_top5=np.argsort(-raw,kind="stable")[:5].tolist(),
                fp64_top5=np.argsort(-fp,kind="stable")[:5].tolist(),
                note="RTL must match the fixed-point reference, not necessarily the floating-point model.")
    return spec,report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path);p.add_argument("outdir",type=Path)
    p.add_argument("--tokens",type=int,nargs="+")
    p.add_argument("--prompt",default="Once upon")
    p.add_argument("--full-logits",action="store_true")
    p.add_argument("--legacy-head-copies",action="store_true",help="Use the original 1D copies (maximum two tokens)")
    p.add_argument("--prefetch-vocab",action="store_true",help="Use double-buffered greedy vocabulary tiles")
    p.add_argument("--align-ddr",action=argparse.BooleanOptionalAction,default=None,
                   help="Match SRAM/DDR load lanes (default enabled with prefetch)")
    p.add_argument("--memory-word-bytes",type=int,choices=(8,16,32),default=8)
    args=p.parse_args()
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(checked_file(args.checkpoint_dir,"tokenizer.json")))
    tokens=args.tokens if args.tokens is not None else tokenizer.encode(args.prompt).ids
    spec,report=make_packed_spec(load_model(args.checkpoint_dir),tokens,not args.full_logits,not args.legacy_head_copies,
                                 prefetch_vocab=args.prefetch_vocab,align_ddr=args.align_ddr,memory_word_bytes=args.memory_word_bytes)
    report["decoded_prompt"]=tokenizer.decode(tokens)
    report["quantized_token_text"]=tokenizer.decode([report["quantized_reference_argmax"]])
    report["fp64_token_text"]=tokenizer.decode([report["fp64_argmax"]])
    generate(args.outdir,spec,require_overlap=args.prefetch_vocab)
    (args.outdir/"checkpoint_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
