"""One-token, absolute-position-zero Qwen2-shaped decoder block.

All data-dependent arithmetic runs on the numerical RTL. This standalone
fixed Q4 program does not establish full Qwen2 checkpoint inference.
Weights use [output,input] row-major HuggingFace linear-layer ordering.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from python.tools.compile_block import (
    DDR_BASE, GUARD, OP_LOAD, OP_STORE, OP_GEMM, OP_LN, OP_SOFTMAX,
    OP_GELU, OP_ADD, OP_MUL, OP_END, Instruction, PackedProgram, _qbytes,
)

HIDDEN=896
HEADS=14
HEAD_WIDTH=64
KV_HEADS=2
KV_WIDTH=128
FFN=4864


def compile_qwen_block(input_codes: list[int], block: dict, *,
                       memory_word_bytes: int=32,
                       ucode_base: int=0xB200,
                       output_tile_rows: int=32,
                       contraction_tile_rows: int=6) -> PackedProgram:
    """Compile one token at position zero, including independent audit stores.

    block contains g1/g2, wq/wk/wv/wo/w1/w_up/w2, weight_scales and optional
    bq/bk/bv. w1 is gate_proj, w_up is up_proj, w2 is down_proj. Activations,
    RMS gamma and optional biases are signed Q4. Position-zero RoPE is the
    mathematical identity; every QK dot, softmax and context is still
    computed by numerical RTL. No cached prefix or position>0 support.
    """
    if type(memory_word_bytes) is not int or memory_word_bytes not in (8,16,32):
        raise ValueError("unsupported physical word width")
    if type(ucode_base) is not int or not 0x1000<=ucode_base<=0xFFF0 or ucode_base%16:
        raise ValueError("invalid microcode base")
    for tile in (output_tile_rows,contraction_tile_rows):
        if type(tile) is not int or tile<1:raise ValueError("invalid projection tile")
    shapes={"wq":(HIDDEN,HIDDEN),"wk":(KV_WIDTH,HIDDEN),"wv":(KV_WIDTH,HIDDEN),
            "wo":(HIDDEN,HIDDEN),"w1":(FFN,HIDDEN),"w_up":(FFN,HIDDEN),"w2":(HIDDEN,FFN)}
    scales=block.get("weight_scales",{})
    if not isinstance(scales,dict) or set(scales)-set(shapes):raise ValueError("invalid weight scales")
    for key in shapes:
        pair=scales.get(key,(1,4))
        if not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(type(v) is not int for v in pair) or not 1<=pair[0]<=255 or not 0<=pair[1]<=62:raise ValueError(f"invalid {key} scale")
        if key not in block:raise ValueError(f"missing {key}")
    raw_input=_qbytes(input_codes,HIDDEN,"input")
    gamma1=_qbytes(block.get("g1"),HIDDEN,"g1")
    gamma2=_qbytes(block.get("g2"),HIDDEN,"g2")
    tile_capacity=max(min(output_tile_rows,HIDDEN)*HIDDEN,
                      min(output_tile_rows,FFN)*HIDDEN,
                      min(contraction_tile_rows,HIDDEN)*FFN)
    if tile_capacity>65535:raise ValueError("weight tile exceeds DMA count")
    sram=bytearray(65536);ddr=bytearray([GUARD]);instructions=[];loads=[];audits=[]
    slots={};cursor=0x100;align=max(16,memory_word_bytes)
    def reserve(name,count):
        nonlocal cursor
        addr=cursor
        if addr+count>=ucode_base:raise ValueError(f"{name}: workspace exceeds SRAM")
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        cursor=(addr+count+2+align-1)&~(align-1)
        slots[name]={"sram":addr,"nbytes":count}
        return addr
    x=reserve("residual",HIDDEN)
    param=reserve("gamma_bias",HIDDEN)
    norm=reserve("norm",HIDDEN)
    q=reserve("query_context",HIDDEN)
    k=reserve("key",KV_WIDTH)
    v=reserve("value",KV_WIDTH)
    out=reserve("projection",HIDDEN)
    gate=reserve("gate",FFN)
    up=reserve("up",FFN)
    logits=reserve("attention_logits",HEADS)
    probs=reserve("attention_probs",HEADS)
    weight=reserve("weight_scratch",tile_capacity)
    def load(addr,payload):
        if not 0<len(payload)<=65535:raise ValueError("invalid DMA count")
        pad=(addr-DDR_BASE-len(ddr))&(memory_word_bytes-1)
        ddr.extend(bytes([GUARD])*pad)
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        instructions.append(Instruction(OP_LOAD,dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
        loads.append([ext,len(payload)])
    def audit(name,addr,count,final=False):
        ddr.append(GUARD)
        ext=DDR_BASE+len(ddr)
        ddr.extend(bytes([GUARD])*(count+1))
        instructions.append(Instruction(OP_STORE,dst=ext&65535,src0=addr,m=count,imm=ext>>16))
        if not final:audits.append({"tensor":name,"ddr":ext,"nbytes":count})
        return ext
    def rms(name,src,gamma):
        load(param,gamma)
        instructions.append(Instruction(OP_LN,4,dst=norm,src0=src,src1=param,m=1,n=HIDDEN))
        audit(name,norm,HIDDEN)
    def projection(name,key,src,dst,bias=None):
        n,iw=shapes[key]
        raw=_qbytes(block[key],n*iw,key)
        tile=contraction_tile_rows if iw==FFN else output_tile_rows
        mult,shift=scales.get(key,(1,4))
        for begin in range(0,n,tile):
            rows=min(tile,n-begin)
            load(weight,raw[begin*iw:(begin+rows)*iw])
            instructions.append(Instruction(OP_GEMM,3,dst=dst+begin,src0=src,src1=weight,m=1,n=rows,k=iw,
                                            imm=(mult<<8)|shift))
        audit(name+"_raw" if bias in block else name,dst,n)
        if bias in block:
            load(param,_qbytes(block[bias],n,bias))
            instructions.append(Instruction(OP_ADD,dst=dst,src0=dst,src1=param,n=n))
            audit(name,dst,n)
    load(x,raw_input)
    rms("rms1",x,gamma1)
    projection("Q","wq",norm,q,"bq")
    projection("K","wk",norm,k,"bk")
    projection("V","wv",norm,v,"bv")
    for h in range(HEADS):
        qoff=h*HEAD_WIDTH
        kvoff=(h//(HEADS//KV_HEADS))*HEAD_WIDTH
        # Q4 Q/K dot scaled by 1/sqrt(64)=1/8 -> shift 7.
        instructions.append(Instruction(OP_GEMM,3,dst=logits+h,src0=q+qoff,
                                        src1=k+kvoff,m=1,n=1,k=HEAD_WIDTH,imm=0x0107))
        instructions.append(Instruction(OP_SOFTMAX,1,dst=probs+h,src0=logits+h,m=1,n=1))
        # A single visible value: actual probability-times-V GEMM. The
        # 129/2^14 factor approximates 1/127; at probability127 this
        # rounds to exactly V for every signed INT8 code.
        instructions.append(Instruction(OP_GEMM,2,dst=q+qoff,src0=probs+h,
                                        src1=v+kvoff,m=1,n=HEAD_WIDTH,k=1,imm=(129<<8)|14))
    audit("attention_logits",logits,HEADS);audit("attention_probs",probs,HEADS)
    audit("context",q,HIDDEN)
    projection("attention_output","wo",q,out)
    instructions.append(Instruction(OP_ADD,dst=x,src0=x,src1=out,n=HIDDEN))
    audit("residual1",x,HIDDEN)
    rms("rms2",x,gamma2)
    projection("gate","w1",norm,gate)
    projection("up","w_up",norm,up)
    instructions.append(Instruction(OP_GELU,2,dst=gate,src0=gate,n=FFN))
    audit("silu",gate,FFN)
    instructions.append(Instruction(OP_MUL,1,dst=gate,src0=gate,src1=up,n=FFN))
    audit("gated",gate,FFN)
    projection("down","w2",gate,out)
    instructions.append(Instruction(OP_ADD,dst=x,src0=x,src1=out,n=HIDDEN))
    external=audit("output",x,HIDDEN,final=True)
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>len(sram):raise ValueError("program exceeds microcode space")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-q4-qwen-one-block-pos0-v1","position":0,
        "hidden":HIDDEN,"heads":HEADS,"kv_heads":KV_HEADS,"ffn":FFN,
        "memory_word_bytes":memory_word_bytes,"ucode_base":ucode_base,
        "output_tile_rows":output_tile_rows,"contraction_tile_rows":contraction_tile_rows,
        "instruction_count":len(instructions),"workspace_peak_end":cursor,
        "ddr_base":DDR_BASE,"output_ddr":external,"output_sram":x,"output_nbytes":HIDDEN,
        "loads":loads,"audits":audits,"slots":slots,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path);p.add_argument("outdir",type=Path)
    a=p.parse_args();compile_qwen_block(**json.loads(a.spec.read_text())).write(a.outdir)
