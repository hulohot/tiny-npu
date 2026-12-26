"""Pack one signed INT16 residual, multiply, SiLU or fused SwiGLU."""
from __future__ import annotations
import struct
from python.tools.compile_block import DDR_BASE,GUARD,UCODE_BASE,OP_LOAD,OP_STORE,OP_END,Instruction,PackedProgram

OPS={"add":0x0e,"mul":0x0f,"silu":0x10,"swiglu":0x11}


def compile_precision_vector(operation,input_a,input_b,frac_a,frac_b,frac_y,
                             in_place=None,odd_addresses=False,
                             memory_word_bytes=32,ucode_base=UCODE_BASE):
    n=len(input_a)
    if operation not in OPS or not 1<=n<=32767:
        raise ValueError("invalid vector operation/count")
    if operation=="silu":
        if input_b is not None or in_place=="b":raise ValueError("SiLU has one input")
    elif input_b is None or len(input_b)!=n:raise ValueError("binary operand shape mismatch")
    if any(type(v) is not int or not -32768<=v<=32767 for v in [*input_a,*(input_b or [])]):
        raise ValueError("signed INT16 codes required")
    if any(type(v) is not int or not -16<=v<=16 for v in [frac_a,frac_b,frac_y]):
        raise ValueError("binary points must be signed -16..16")
    if in_place not in (None,"a","b") or memory_word_bytes not in (8,16,32) or type(ucode_base) is not int or not 0x1000<=ucode_base<=0xfff0 or ucode_base%16:
        raise ValueError("invalid alias/word width or microcode base")
    raw=lambda v:struct.pack(f"<{len(v)}h",*v)
    sram=bytearray(65536);ddr=bytearray([GUARD]);instructions=[];loads=[];tensors={}
    align=max(16,memory_word_bytes);cursor=0x100
    def reserve(name,count):
        nonlocal cursor
        addr=cursor+int(odd_addresses)
        if addr+count>=ucode_base:raise ValueError("SRAM workspace exceeded")
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        cursor=(addr+count+2+align-1)&~(align-1)
        tensors[name]={"sram":addr,"nbytes":count,"shape":[count//2],"guarded":True}
        return addr
    def load(addr,payload):
        pad=(addr-DDR_BASE-len(ddr))&(memory_word_bytes-1)
        ddr.extend(bytes([GUARD])*pad)
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        instructions.append(Instruction(OP_LOAD,dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
        loads.append([ext,len(payload)])
    a=reserve("output" if in_place=="a" else "input_a",2*n);load(a,raw(input_a))
    b=0
    if operation!="silu":
        b=reserve("output" if in_place=="b" else "input_b",2*n);load(b,raw(input_b))
    y=a if in_place=="a" else b if in_place=="b" else reserve("output",2*n)
    instructions.append(Instruction(OPS[operation],frac_a&255,dst=y,src0=a,src1=b,n=n,k=frac_b&255,imm=frac_y&255))
    ddr.append(GUARD);external=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(2*n+1))
    instructions.append(Instruction(OP_STORE,dst=external&65535,src0=y,m=2*n,imm=external>>16))
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>65536:raise ValueError("instruction SRAM exceeded")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-vector16-v1","operation":operation,"count":n,"frac_a":frac_a,
        "frac_b":frac_b,"frac_y":frac_y,"in_place":in_place,
        "memory_word_bytes":memory_word_bytes,"ucode_base":ucode_base,"instruction_count":len(instructions),
        "workspace_peak_end":cursor,"ddr_base":DDR_BASE,"output_ddr":external,"output_sram":y,
        "output_nbytes":2*n,"loads":loads,"tensors":tensors,
    })
