"""Generate executable packed RTL fixtures and independent FP64 golden checks."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

from python.tools.compile_block import compile_blocks, Instruction
from python.tools.quantize_matrix import quantize_matrix
from python.golden.reference import layernorm_golden, softmax_golden, gelu_golden


def pattern(n, seed):
    return [((i*19 + seed*13 + i*i*3) % 35)-17 for i in range(n)]


def make_spec(m, d, f, layers, heads=1):
    blocks = []
    for i in range(layers):
        b = {key: pattern(d*d, s+i*7) for s, key in enumerate(("wq","wk","wv","wo"),1)}
        b.update(w1=pattern(d*f,5+i*7), w2=pattern(f*d,6+i*7),
                 g1=([16,15,19,13]*d)[:d], b1=([-2,1,0,3]*d)[:d],
                 g2=([14,17,16,18]*d)[:d], b2=([1,-3,2,0]*d)[:d])
        # Second case also verifies broadcast projection biases.
        if layers > 1 or heads > 1:
            for k, n in (("bq",d),("bk",d),("bv",d),("bo",d),("bf1",f),("bf2",d)):
                b[k] = [x//4 for x in pattern(n,i+8)]
        blocks.append(b)
    input_codes = [-22,7,13,-4,18,-17,3,11,8,24,-15,-6,-12,14,5,27][:m*d]
    if m*d > len(input_codes):
        input_codes=pattern(m*d,12)
    return dict(tokens=m, hidden=d, ffn=f, input_codes=input_codes, blocks=blocks, heads=heads)


def reference(spec):
    """Independent array math; does not inspect emitted instructions."""
    m,d,f=spec["tokens"],spec["hidden"],spec["ffn"]
    heads=spec.get("heads",1)
    llama=spec.get('architecture','gpt2')=='llama'
    kv_heads=spec.get('kv_heads') or heads
    h=d//heads
    kv_width=kv_heads*h
    rf=spec.get("residual_frac",4)
    pf=4 if rf==4 else 10
    golden={}
    def save(name, val):
        val=np.asarray(val,dtype=np.int8)
        golden[name]=val
        return val
    def saturate(a):
        return np.clip(a,-128,127).astype(np.int8)
    def mm(a,b,scale=1,shift=4):
        return saturate(np.floor((a.astype(np.int64)@b.astype(np.int64))*scale/(2**shift)+0.5))
    def rms(a,g):
        # Mathematical integer reference for Q4 RMS normalization: exact
        # population sum of squares, integer sqrt of the scaled radicand,
        # then independent quotient/remainder ties-to-even rounding.
        ans=[]
        for row in a.astype(int):
            width=len(row)
            root=math.isqrt((width*sum(int(v)**2 for v in row)<<32)+(width*width<<24))
            vals=[]
            for x,z in zip(row,g.astype(int)):
                num=int(x)*int(z)*width*(1<<16)
                q,r=divmod(abs(num),root)
                q+=int(2*r>root or (2*r==root and q%2))
                vals.append(-q if num<0 else q)
            ans.append(vals)
        return saturate(ans)
    def rotate(name, a, prefix, width):
        # Independently rotate split-half components directly, not via GEMM;
        # record the coefficient image separately for verifying loads.
        arr=a.reshape(m,width//h,h).astype(np.int64)
        out=np.empty_like(arr)
        half=h//2
        theta=spec.get('rope_theta',10000.0)
        for row in range(m):
            freq=theta**(-2*np.arange(half)/h)
            c=np.round(64*np.cos(row*freq)).astype(np.int64)
            t=np.round(64*np.sin(row*freq)).astype(np.int64)
            out[row,:,:half]=(arr[row,:,:half]*c-arr[row,:,half:]*t+32)//64
            out[row,:,half:]=(arr[row,:,:half]*t+arr[row,:,half:]*c+32)//64
            if name=='Q' or kv_width!=d:
                coeff=np.zeros((width,width),dtype=np.int8)
                for base in range(0,width,h):
                    for i in range(half):
                        coeff[base+i,base+i]=c[i]
                        coeff[base+i,base+i+half]=t[i]
                        coeff[base+i+half,base+i]=-t[i]
                        coeff[base+i+half,base+i+half]=c[i]
                save(prefix+f"rope_coef{name}{row}",coeff)
        return save(prefix+"rotated_"+name,saturate(out).reshape(m,width))
    x=save("input",np.array(spec["input_codes"]).reshape(m,d))
    for i,b in enumerate(spec["blocks"]):
        prefix=f"block{i}."
        def norm(name,a,gamma,beta):
            g=save(prefix+gamma,b[gamma]); z=save(prefix+beta,[0]*d if llama else b[beta])
            return save(prefix+name,rms(a,g) if llama else layernorm_golden(a,g,z,input_frac_bits=rf))
        def proj(name,a,w,bias,iw,ow,in_frac=4,out_frac=4):
            wgt=save(prefix+w,np.array(b[w]).reshape(iw,ow))
            multiplier,shift=b.get("weight_scales",{}).get(w,(1,4))
            y=save(prefix+name,mm(a,wgt,multiplier,shift+in_frac-out_frac))
            if bias in b:
                repeated=save(prefix+bias,np.tile(b[bias],(m,1)))
                y=save(prefix+name+"_bias",saturate(y.astype(int)+repeated))
            return y
        n=norm("ln1",x,"g1","b1")
        q=proj("Q",n,"wq","bq",d,d,out_frac=pf)
        k=proj("K",n,"wk","bk",d,kv_width,out_frac=pf)
        v=proj("V",n,"wv","bv",d,kv_width,out_frac=pf)
        if llama:
            q=rotate("Q",q,prefix,d); k=rotate("K",k,prefix,kv_width)
        if heads==1:
            logits=save(prefix+"logits",mm(q,k.T,1,2*pf-4+(d.bit_length()-1)//2))
            p=save(prefix+"prob",softmax_golden(logits,True))
            context=save(prefix+"context",mm(p,v,129,14))
        else:
            # Independent NumPy vectorized head layout, no instruction inspection.
            qh=q.reshape(m,heads,h).transpose(1,0,2)
            kh,vh=(np.repeat(a.reshape(m,kv_heads,h).transpose(1,0,2),heads//kv_heads,axis=0) for a in (k,v))
            logits=mm(qh,kh.transpose(0,2,1),1,2*pf-4+(h.bit_length()-1)//2)
            probs=np.array([softmax_golden(row,True) for row in logits])
            contexts=mm(probs,vh,129,14)
            for j in range(heads):
                hp=f"{prefix}head{j}."
                for name,t in (("Q",qh),("K",kh),("V",vh),("logits",logits),
                               ("prob",probs),("context",contexts)):
                    save(hp+name,t[j])
            context=save(prefix+"context",contexts.transpose(1,0,2).reshape(m,d))
        out=proj("proj",context,"wo","bo",d,d,pf,rf)
        r=save(prefix+"residual1",saturate(x.astype(int)+out))
        n2=norm("ln2",r,"g2","b2")
        exp=proj("expand",n2,"w1","bf1",d,f,out_frac=pf)
        act=save(prefix+"gelu",saturate(np.rint(exp.astype(float)/(1+np.exp(-exp.astype(float)/16)))) if llama else gelu_golden(exp,frac_bits=pf))
        if llama:
            up=proj("up",n2,"w_up","b_up",d,f,out_frac=pf)
            act=save(prefix+"gated",saturate((act.astype(np.int64)*up.astype(np.int64)+8)//16))
        con=proj("contract",act,"w2","bf2",f,d,pf,rf)
        x=save(prefix+"output",saturate(r.astype(int)+con))
    if "lm_head" in spec:
        head=spec["lm_head"]
        g=save("final.gamma",head["gamma"]); b=save("final.beta",[0]*d if llama else head["beta"])
        final=save("final.norm",rms(x[-1:],g) if llama else layernorm_golden(x[-1:],g,b,input_frac_bits=rf))
        mat=np.asarray(head["weights"],dtype=np.int8).reshape(head["vocab"],d)
        output=(final.astype(np.int64)@mat.astype(np.int64).T).astype("<i4").ravel()
        tile=min(head.get("tile_rows",8192),head["vocab"])
        # Reused scratch retains the trailing previous tile on the final short tile.
        weight_scratch=[np.full((tile,d),0xA5,dtype=np.uint8)]
        if head.get("prefetch",False) and len(mat)>tile:
            weight_scratch.append(np.full((min(tile,len(mat)-tile),d),0xA5,dtype=np.uint8))
        l_scratch=np.full(tile*4,0xA5,dtype=np.uint8)
        for start in range(0,len(mat),tile):
            n=min(tile,len(mat)-start)
            weight_scratch[(start//tile)%len(weight_scratch)][:n]=mat[start:start+n].view(np.uint8)
            l_scratch[:n*4]=output[start:start+n].view(np.uint8)
        golden["final.weight_scratch"]=weight_scratch[0]
        if len(weight_scratch)>1:golden["final.weight_scratch_alt"]=weight_scratch[1]
        if head.get("greedy",False):
            golden["final.token"]=np.asarray([np.argmax(output)],dtype="<u4")
        else:
            golden["final.logit_scratch"]=l_scratch
        return golden,output
    return golden,x


def generate(path, spec, require_overlap=False):
    packed=compile_blocks(**spec)
    packed.write(path)
    (path/"spec.json").write_text(json.dumps(spec,indent=2)+"\n")
    golden,out=reference(spec)
    layout=packed.manifest
    if set(golden)!=set(layout["tensors"]):
        raise AssertionError("compiler and golden tensor sets differ")
    lines=[f'{layout["ddr_base"]} {layout["output_ddr"]} {layout["output_nbytes"]} {layout["instruction_count"]}']
    if layout["ucode_base"]!=0xF600:
        lines[0]+=f' {layout["ucode_base"]}'
    for name,t in layout["tensors"].items():
        raw=golden[name].tobytes()
        assert len(raw)==t["nbytes"]
        if not layout.get("reuse_workspace") or t["retained"]:
            tag="T" if t.get("guarded",True) else "S"
            lines.append(f'{tag} {name} {t["sram"]} {raw.hex()}')
    for addr in layout.get("workspace_guards",[]):
        lines.append(f"G {addr}")
    for audit in layout.get("audit_layers",[]):
        raw=golden[audit["tensor"]].tobytes()
        assert len(raw)==audit["nbytes"]
        lines.append(f'D {audit["tensor"]} {audit["ddr"]} {raw.hex()}')
    for addr,n in layout["loads"]:
        lines.append(f'R {addr} {n}')
    greedy=spec.get("lm_head",{}).get("greedy",False)
    if greedy:
        token=int(np.argmax(out))
        lines.append(f'O {token.to_bytes(4,"little").hex()}')
        lines.append(f"K {token}")
    else:
        lines.append(f'O {out.tobytes().hex()}')
        if "lm_head" in spec:
            lines.append(f"L {int(np.argmax(out))}")
    if require_overlap:lines.append("P 1")
    (path/"checks.txt").write_text("\n".join(lines)+"\n")


def check_rejections():
    spec=make_spec(4,4,8,1)
    assert Instruction(3,2,0x1234,0x5678,0x9abc,1,2,3,0x0104).pack()==bytes.fromhex("030234127856bc9a0100020003000401")
    for invalid in (dict(tokens=17),dict(hidden=3),dict(ffn=65535),dict(input_codes=[256]*16),dict(blocks=[]),
                    dict(blocks=spec["blocks"]*20),dict(heads=3),dict(heads=2),dict(heads=0)):
        try:
            compile_blocks(**(spec|invalid))
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid spec {invalid.keys()}")

    for bad in ([0,4],[256,4],[1,63],[1,-1],[1.2,4]):
        spec=make_spec(3,8,12,1,2)
        spec["blocks"][0]["weight_scales"]={"wq":bad}
        try:
            compile_blocks(**spec)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid explicit weight scale")
    for invalid in ({"vocab":0,"tile_rows":16},{"vocab":4,"tile_rows":20000},
                    {"vocab":4,"tile_rows":2,"weight_scale":[1,4],"weights":[0]}):
        try:
            compile_blocks(**(make_spec(4,4,8,1)|{"lm_head":invalid}))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid LM-head shape")
    # Real small-magnitude weights must not disappear under uniform Q4.
    original=np.array([[-0.022,0.017],[0.005,0.031]],dtype=float)
    codes,(multiplier,shift)=quantize_matrix(original)
    assert np.count_nonzero(codes)==original.size
    scale=multiplier/2**shift
    assert np.max(np.abs(codes.astype(float)*scale-original))<=scale/2+1e-12


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    check_rejections()
    generate(args.out/"single",make_spec(4,4,8,1))
    generate(args.out/"stack",make_spec(3,4,6,2))
    generate(args.out/"multihead",make_spec(3,8,12,1,2))
    generate(args.out/"tinyshape",make_spec(3,2,8,2,2))
    scaled=make_spec(3,8,12,1,2)
    for b in scaled["blocks"]:
        b["weight_scales"]={"wq":[3,8],"wk":[7,8],"wv":[5,7],"wo":[9,8],"w1":[31,10],"w2":[17,9]}
        for w in b["weight_scales"]:
            b[w]=[max(-128,min(127,v*7)) for v in b[w]]
    generate(args.out/"scaled",scaled)
    mixed=make_spec(3,2,8,2,2)
    mixed["residual_frac"]=11
    for b in mixed["blocks"]:
        b["weight_scales"]={w:[3+i,10] for i,w in enumerate(("wq","wk","wv","wo","w1","w2"))}
    generate(args.out/"mixed",mixed)
    mixed["residual_frac"]=10
    generate(args.out/"mixed10",mixed)
    with_head=make_spec(3,2,8,2,2)
    with_head["residual_frac"]=11
    for b in with_head["blocks"]:
        b["weight_scales"]={w:[3+i,10] for i,w in enumerate(("wq","wk","wv","wo","w1","w2"))}
    with_head["lm_head"]={"vocab":37,"tile_rows":16,"weights":pattern(37*2,9),
                          "weight_scale":[7,10],"gamma":[16,19],"beta":[-1,2]}
    generate(args.out/"head",with_head)
    with_head["ucode_base"]=0xE000
    generate(args.out/"relocated",with_head)
    with_head["lm_head"]["greedy"]=True
    generate(args.out/"greedy",with_head)
    # Deterministic signed negative scores and a tie spanning two DMA tiles.
    head=with_head["lm_head"]
    head.update(gamma=[0,0],beta=[16,16],weights=[-8]*74,tile_rows=16)
    head["weights"][2*15:2*15+2]=[-1,-1]
    head["weights"][2*36:2*36+2]=[-1,-1]
    generate(args.out/"greedy_tie",with_head)
    head["weights"][2*36:2*36+2]=[1,1]
    generate(args.out/"greedy_last",with_head)
    head.update(vocab=1,tile_rows=1,weights=[-128,-128])
    generate(args.out/"greedy_single",with_head)
    # 64x128 layers formerly exceed the 64KiB SRAM address space after
    # two blocks. Vary optional biases to exercise differing scope layouts.
    deep=make_spec(8,64,128,8)
    deep["ucode_base"]=0xe000
    for i,b in enumerate(deep["blocks"]):
        if i%2==0:
            del b["bo"];del b["bf1"]
    try:
        compile_blocks(**deep)
    except ValueError as exc:
        assert "SRAM allocation exceeds" in str(exc)
    else:
        raise AssertionError("retained workspace unexpectedly fit")
    deep.update(reuse_workspace=True,audit_layers=True)
    generate(args.out/"reuse_deep",deep)
    # Different head workspace overlaps previous layer scratch and
    # independently checks both full logits and hardware argmax.
    reuse_head=make_spec(3,8,12,3,2)
    reuse_head.update(reuse_workspace=True,audit_layers=True,ucode_base=0xe000)
    reuse_head["lm_head"]={"vocab":37,"tile_rows":19,"weights":pattern(37*8,7),
                          "weight_scale":[7,10],"gamma":[16]*8,"beta":[0]*8}
    generate(args.out/"reuse_logits",reuse_head)
    reuse_head["lm_head"]["greedy"]=True
    reuse_head["audit_layers"]=False
    generate(args.out/"reuse_greedy",reuse_head)

    # Target shape of a 64-wide, 8-layer GPT-2 style research model.
    # This intentionally uses synthetic weights and a small vocabulary.
    compact=make_spec(2,64,256,8,16)
    compact.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,ucode_base=0x8000)
    for block in compact["blocks"]:
        block["weight_scales"]={w:[1,8] for w in ("wq","wk","wv","wo","w1","w2")}
    compact["lm_head"]={"vocab":257,"tile_rows":97,"weights":pattern(257*64,9),
                        "weight_scale":[7,10],"gamma":[16]*64,"beta":[0]*64,"greedy":True}
    generate(args.out/"compact_wide",compact)
    # Contrast with audit-free, final-live scratch checks on small multihead.
    small=make_spec(3,8,12,2,2)
    small.update(reuse_workspace=True,compact_workspace=True,ucode_base=0xe000)
    generate(args.out/"compact_hidden",small)

    # Batched gather/scatter permits a larger prefix with constant
    # instruction count across sequence length. Same independent goldens.
    strided=make_spec(8,64,256,8,16)
    strided.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
                   strided_heads=True,ucode_base=0xa800)
    for block in strided["blocks"]:
        block["weight_scales"]={w:[1,8] for w in ("wq","wk","wv","wo","w1","w2")}
    strided["lm_head"]={"vocab":257,"tile_rows":97,"weights":pattern(257*64,9),
                        "weight_scale":[7,10],"gamma":[16]*64,"beta":[0]*64,"greedy":True}
    generate(args.out/"strided_wide",strided)
    small=make_spec(3,8,12,2,2)
    small.update(strided_heads=True)
    generate(args.out/"strided_small",small)

    # Same independent output/reference, but two disjoint vocabulary
    # buffers are exercised through multiple overlapping launches.
    overlap=make_spec(3,64,128,2,16)
    overlap.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
                   strided_heads=True,ucode_base=0xa000)
    overlap["lm_head"]={"vocab":257,"tile_rows":96,"weights":pattern(257*64,9),
                        "weight_scale":[7,10],"gamma":[16]*64,"beta":[0]*64,
                        "greedy":True,"prefetch":True}
    generate(args.out/"prefetch_vocab",overlap,require_overlap=True)
    # Two-tile partial tail: the second slot is sized to the actual tail.
    overlap["lm_head"].update(vocab=111,gamma=[0]*64,beta=[16]*64,
                              weights=[-3]*(111*64))
    # Winner lives in the final short alternate buffer; merely loading
    # that tile without consuming it in GEMM cannot pass token checking.
    overlap["lm_head"]["weights"][110*64:111*64]=[5]*64
    generate(args.out/"prefetch_tail",overlap,require_overlap=True)

    # Single-word dot products on consecutive output rows; all scores
    # are negative and tied across multiple tiles including a short tail.
    # The independent golden argmax must retain the lowest token ID.
    fast_tie=make_spec(1,8,16,1,2)
    fast_tie.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
                    strided_heads=True,align_ddr=True,ucode_base=0xa000)
    fast_tie["lm_head"]={"vocab":9,"tile_rows":4,"weights":[-7]*(9*8),
                         "weight_scale":[7,10],"gamma":[0]*8,"beta":[16]*8,"greedy":True}
    generate(args.out/"fast_select_tie",fast_tie)

    proj_fast=make_spec(1,8,16,2,2)
    proj_fast.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
                     strided_heads=True,align_ddr=True,stream_projections=True,ucode_base=0xa000)
    generate(args.out/"fast_projection",proj_fast)

    aligned=make_spec(3,8,13,2,2)
    aligned.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
                   strided_heads=True,align_ddr=True,ucode_base=0xe000)
    aligned["lm_head"]={"vocab":47,"tile_rows":15,"weights":pattern(47*8,5),
                        "weight_scale":[7,10],"gamma":[16]*8,"beta":[0]*8}
    generate(args.out/"aligned_logits",aligned)
    # An odd hidden width and tile size requires independent per-tile padding.
    odd=make_spec(2,3,7,2,3)
    odd.update(reuse_workspace=True,compact_workspace=True,audit_layers=True,
               strided_heads=True,align_ddr=True,ucode_base=0xe000)
    odd["lm_head"]={"vocab":13,"tile_rows":5,"weights":pattern(13*3,7),
                    "weight_scale":[7,10],"gamma":[16]*3,"beta":[0]*3,"greedy":True,"prefetch":True}
    # Tiny GEMM may finish before fetch; exact outputs matter, not a minimum overlap.
    generate(args.out/"aligned_odd",odd)
