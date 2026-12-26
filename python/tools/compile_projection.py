"""Compile an output-tiled, one-row signed INT8 projection for real RTL.

This deliberately separate primitive is not a complete large-model compiler:
it retains one activation vector and output vector in SRAM and streams each
output-major weight tile from DDR. Each GEMM spans the entire K dimension so
requantization is applied exactly once, after the complete accumulation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from python.tools.compile_block import (
    DDR_BASE, GUARD, UCODE_BASE, OP_LOAD, OP_STORE, OP_GEMM, OP_LN, OP_ADD,
    OP_END, Instruction, PackedProgram, _qbytes,
)


def compile_projection(input_codes: list[int], weights: list[int], outputs: int,
                       weight_scale: list[int], tile_rows: int = 32,
                       rms_gamma: list[int] | None = None,
                       bias_codes: list[int] | None = None,
                       memory_word_bytes: int = 8,
                       ucode_base: int = UCODE_BASE) -> PackedProgram:
    """Input/output activations are Q4.

    Weights are flattened [output, input] in HuggingFace storage order.
    Requantization multiplier/shift is the per-matrix weight scale; any
    optional Q4 bias is added after signed saturation. A supplied RMS
    gamma inserts actual RTL RMSNorm before projection, not host inference.
    """
    k=len(input_codes)
    if not 1<=k<=65535 or type(outputs) is not int or not 1<=outputs<=65535:
        raise ValueError("projection dimensions must fit 16-bit instructions")
    if type(tile_rows) is not int or tile_rows<1:
        raise ValueError("tile_rows must be a positive integer")
    if memory_word_bytes not in (8,16,32):
        raise ValueError("unsupported memory word width")
    if type(ucode_base) is not int or not 0x1000<=ucode_base<=0xFFF0 or ucode_base%16:
        raise ValueError("invalid microcode base")
    if not isinstance(weight_scale,(list,tuple)) or len(weight_scale)!=2 or any(type(v) is not int for v in weight_scale) or not 1<=weight_scale[0]<=255 or not 0<=weight_scale[1]<=62:
        raise ValueError("weight_scale must be [positive uint8 multiplier, shift 0..62]")
    raw_input=_qbytes(input_codes,k,"input")
    raw_weights=_qbytes(weights,k*outputs,"weights")
    tile_rows=min(outputs,tile_rows)
    if tile_rows*k>65535:
        raise ValueError("weight tile exceeds DMA count")
    if rms_gamma is not None and k>1024:
        raise ValueError("RMS width exceeds verified 1024-element limit")
    sram=bytearray(65536); ddr=bytearray([GUARD])
    instructions=[]; loads=[]; tensors={}
    align=max(16,memory_word_bytes)
    cursor=0x100
    def reserve(name,shape,count):
        nonlocal cursor
        addr=cursor
        if addr+count>=ucode_base: raise ValueError(f"{name}: SRAM workspace exceeded")
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        cursor=(addr+count+2+align-1)&~(align-1)
        tensors[name]={"sram":addr,"shape":shape,"nbytes":count,"guarded":True}
        return addr
    def load(addr,payload):
        # Match byte lanes to permit full-width aligned bursts and preserve
        # tail guards. Padding is outside the DMA interval.
        pad=(addr-DDR_BASE-len(ddr))&(memory_word_bytes-1)
        ddr.extend(bytes([GUARD])*pad)
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        instructions.append(Instruction(OP_LOAD,dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
        loads.append([ext,len(payload)])
        return ext
    x=reserve("input",[1,k],k);load(x,raw_input)
    if rms_gamma is not None:
        g=reserve("gamma",[k],k);load(g,_qbytes(rms_gamma,k,"rms_gamma"))
        norm=reserve("normalized",[1,k],k)
        instructions.append(Instruction(OP_LN,4,dst=norm,src0=x,src1=g,m=1,n=k))
        x=norm
    y=reserve("output",[1,outputs],outputs)
    slot=reserve("weight_scratch",[tile_rows,k],tile_rows*k)
    for start in range(0,outputs,tile_rows):
        n=min(tile_rows,outputs-start)
        load(slot,raw_weights[start*k:(start+n)*k])
        instructions.append(Instruction(OP_GEMM,3,dst=y+start,src0=x,src1=slot,m=1,n=n,k=k,
                                        imm=(weight_scale[0]<<8)|weight_scale[1]))
    if bias_codes is not None:
        b=reserve("bias",[outputs],outputs);load(b,_qbytes(bias_codes,outputs,"bias"))
        instructions.append(Instruction(OP_ADD,dst=y,src0=y,src1=b,n=outputs))
    ddr.append(GUARD)
    external=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(outputs+1))
    instructions.append(Instruction(OP_STORE,dst=external&65535,src0=y,m=outputs,imm=external>>16))
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>len(sram):raise ValueError("program exceeds instruction SRAM")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-q4-tiled-projection-v1","input_width":k,"outputs":outputs,
        "tile_rows":tile_rows,"weight_scale":list(weight_scale),"memory_word_bytes":memory_word_bytes,
        "ucode_base":ucode_base,"instruction_count":len(instructions),"workspace_peak_end":cursor,
        "ddr_base":DDR_BASE,"output_ddr":external,"output_sram":y,"output_nbytes":outputs,
        "loads":loads,"tensors":tensors,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec",type=Path);p.add_argument("outdir",type=Path)
    args=p.parse_args()
    compile_projection(**json.loads(args.spec.read_text())).write(args.outdir)
