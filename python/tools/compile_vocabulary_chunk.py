"""Bounded raw or greedy vocabulary chunks for real INT8 RTL LM-head GEMM.

A large vocabulary is split across independent launches, each fitting
microcode, SRAM, and DMA limits. Greedy chunks return a global uint32
token and its signed int32 raw score. The host may reduce actual verified
chunk maxima without computing matrix products or using reference logits.
"""
from __future__ import annotations
import argparse
import json
import struct
from pathlib import Path

from python.tools.compile_block import (
    DDR_BASE, GUARD, OP_LOAD, OP_STORE, OP_GEMM, OP_LN, OP_END,
    Instruction, PackedProgram, _qbytes,
)


def compile_vocabulary_chunk(input_codes: list[int], weights, outputs: int,
                             token_start: int=0, *, greedy: bool=True,
                             tile_rows: int=32, rms_gamma: list[int] | None=None,
                             memory_word_bytes: int=32,
                             ucode_base: int=0xE000) -> PackedProgram:
    """Weights are signed INT8 output-major [outputs,input_width] codes.

    For large chunks, pass pre-quantized bytes (e.g. NumPy int8 .tobytes())
    instead of materializing Python integers for the entire vocabulary.
    Raw mode returns outputs little-endian INT32 dot products; greedy mode
    returns <uint32 global_id, int32 winning_score> selected in RTL.
    """
    k=len(input_codes)
    if type(outputs) is not int or not 1<=outputs<=65535 or not 1<=k<=65535:
        raise ValueError("invalid 16-bit chunk dimensions")
    if type(token_start) is not int or token_start<0 or token_start+outputs>2**32:
        raise ValueError("global vocabulary indices exceed uint32")
    if type(greedy) is not bool or type(tile_rows) is not int or tile_rows<1:
        raise ValueError("invalid selection mode or tile")
    if type(memory_word_bytes) is not int or memory_word_bytes not in (8,16,32):
        raise ValueError("invalid physical word")
    if type(ucode_base) is not int or not 0x1000<=ucode_base<=0xFFF0 or ucode_base%16:
        raise ValueError("invalid aligned microcode base")
    if rms_gamma is not None and k>1024:
        raise ValueError("RMS normalization width exceeds verified bound")
    tile_rows=min(outputs,tile_rows)
    if tile_rows*k>65535 or (not greedy and outputs*4>65535):
        raise ValueError("weight/output DMA count exceeds 16 bits")
    xbytes=_qbytes(input_codes,k,"input")
    if isinstance(weights,(bytes,bytearray,memoryview)):
        raw=bytes(weights)
        if len(raw)!=outputs*k:raise ValueError("invalid signed INT8 weight byte count")
    else:raw=_qbytes(weights,outputs*k,"weight")
    sram=bytearray(65536);ddr=bytearray([GUARD]);instructions=[];loads=[];tensors={}
    cursor=0x100;align=max(16,memory_word_bytes)
    def reserve(name,count,shape):
        nonlocal cursor
        addr=cursor
        if addr+count>=ucode_base:raise ValueError(f"{name}: SRAM workspace exceeded")
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        cursor=(addr+count+2+align-1)&~(align-1)
        tensors[name]={"sram":addr,"nbytes":count,"shape":shape}
        return addr
    def load(addr,payload):
        pad=(addr-DDR_BASE-len(ddr))&(memory_word_bytes-1)
        ddr.extend(bytes([GUARD])*pad)
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        instructions.append(Instruction(OP_LOAD,dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
        loads.append([ext,len(payload)])
    x=reserve("input",k,[1,k]);load(x,xbytes)
    if rms_gamma is not None:
        g=reserve("gamma",k,[k]);load(g,_qbytes(rms_gamma,k,"rms_gamma"))
        n=reserve("normalized",k,[1,k]);instructions.append(Instruction(OP_LN,4,dst=n,src0=x,src1=g,m=1,n=k))
        x=n
    out_bytes=8 if greedy else outputs*4
    y=reserve("winner" if greedy else "logits",out_bytes,[out_bytes])
    slot=reserve("weight_scratch",tile_rows*k,[tile_rows,k])
    for start in range(0,outputs,tile_rows):
        n=min(tile_rows,outputs-start)
        load(slot,raw[start*k:(start+n)*k])
        if greedy:
            # Flag7 plus SELECT: encode uint32 token base using M high16,
            # IMM low16; controller normalizes the physical M to 1.
            token=token_start+start
            flags=0x89 | (0x10 if start==0 else 0) | (0x20 if start+n==outputs else 0)
            instructions.append(Instruction(OP_GEMM,flags,dst=y,src0=x,src1=slot,m=token>>16,n=n,k=k,imm=token&65535))
        else:
            instructions.append(Instruction(OP_GEMM,1,dst=y+start*4,src0=x,src1=slot,m=1,n=n,k=k))
    ddr.append(GUARD);ext=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(out_bytes+1))
    instructions.append(Instruction(OP_STORE,dst=ext&65535,src0=y,m=out_bytes,imm=ext>>16))
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>len(sram):raise ValueError("chunk instruction SRAM exceeded")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-vocabulary-chunk-v1","token_start":token_start,
        "outputs":outputs,"input_width":k,"greedy":greedy,"tile_rows":tile_rows,
        "output_encoding":"uint32_token_int32_score_le" if greedy else "int32_logits_le",
        "memory_word_bytes":memory_word_bytes,"ucode_base":ucode_base,
        "instruction_count":len(instructions),"workspace_peak_end":cursor,
        "ddr_base":DDR_BASE,"output_ddr":ext,"output_sram":y,"output_nbytes":out_bytes,
        "loads":loads,"tensors":tensors,
    })


def reduce_chunk_winners(chunks):
    """Reduce actual verified payloads [(token_start, row_count, 8-byte output)].

    Require contiguous ordered chunks and a valid global ID in each.
    No floating-point arithmetic; equal signed scores favor lower ID.
    """
    best=None;end=None
    for start,count,payload in chunks:
        if type(start) is not int or type(count) is not int or count<=0 or start<0 or start+count>2**32 or len(payload)!=8 or (end is not None and start!=end):
            raise ValueError("invalid or non-contiguous vocabulary winner chunks")
        token,score=struct.unpack("<Ii",payload)
        if not start<=token<start+count:raise ValueError("winner outside chunk")
        candidate=(score,-token)
        if best is None or candidate>best:best=candidate
        end=start+count
    if best is None:raise ValueError("empty vocabulary")
    return -best[1],best[0]


def reduce_raw_chunks(chunks):
    """Exact argmax of actual raw signed INT32 bytes, across contiguous chunks."""
    winners=[]
    for start,count,payload in chunks:
        if type(start) is not int or type(count) is not int or count<=0 or start<0 or start+count>2**32 or len(payload)!=count*4:
            raise ValueError("invalid raw logit chunk")
        scores=struct.unpack("<"+"i"*count,payload)
        i=max(range(count),key=lambda j:scores[j])
        winners.append((start,count,struct.pack("<Ii",start+i,scores[i])))
    return reduce_chunk_winners(winners)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path);p.add_argument("outdir",type=Path)
    a=p.parse_args();compile_vocabulary_chunk(**json.loads(a.spec.read_text())).write(a.outdir)
