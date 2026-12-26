"""Pack a two-pass signed INT16 RMSNorm on the numerical SRAM-backed RTL."""
from __future__ import annotations
import struct
from python.tools.compile_block import DDR_BASE,GUARD,UCODE_BASE,OP_LOAD,OP_STORE,OP_END,Instruction,PackedProgram

OP_RMS16=0x0d


def compile_precision_rmsnorm(input_codes,gamma_codes,rows,input_frac,gamma_frac,output_frac,
                              epsilon_shift=20,in_place=False,odd_addresses=False,
                              memory_word_bytes=32,ucode_base=UCODE_BASE):
    n=len(gamma_codes)
    if type(rows) is not int or rows<1 or not 1<=n<=1024 or len(input_codes)!=rows*n:
        raise ValueError("input shape must be rows by gamma width 1..1024")
    if rows>65535 or 2*rows*n>65535:
        raise ValueError("input exceeds SRAM/DMA limits")
    if any(type(v) is not int or not -32768<=v<=32767 for v in [*input_codes,*gamma_codes]):
        raise ValueError("signed INT16 codes required")
    if any(type(v) is not int or not -16<=v<=16 for v in [input_frac,gamma_frac,output_frac]):
        raise ValueError("binary points must be signed -16..16")
    if type(epsilon_shift) is not int or not 16<=epsilon_shift<=24:
        raise ValueError("epsilon exponent must be 16..24")
    if memory_word_bytes not in (8,16,32) or type(ucode_base) is not int or not 0x1000<=ucode_base<=0xfff0 or ucode_base%16:
        raise ValueError("invalid memory word width or microcode base")
    xbytes=struct.pack(f"<{rows*n}h",*input_codes);gbytes=struct.pack(f"<{n}h",*gamma_codes)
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
    x=reserve("output" if in_place else "input",len(xbytes));load(x,xbytes)
    g=reserve("gamma",len(gbytes));load(g,gbytes)
    y=x if in_place else reserve("output",len(xbytes))
    instructions.append(Instruction(OP_RMS16,input_frac&255,dst=y,src0=x,src1=g,m=rows,n=n,k=gamma_frac&255,
                                    imm=epsilon_shift<<8|(output_frac&255)))
    ddr.append(GUARD);external=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(len(xbytes)+1))
    instructions.append(Instruction(OP_STORE,dst=external&65535,src0=y,m=len(xbytes),imm=external>>16))
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>65536:raise ValueError("instruction SRAM exceeded")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-rms16-v1","rows":rows,"dim":n,"input_frac":input_frac,"gamma_frac":gamma_frac,
        "output_frac":output_frac,"epsilon_shift":epsilon_shift,"in_place":in_place,
        "memory_word_bytes":memory_word_bytes,"ucode_base":ucode_base,"instruction_count":len(instructions),
        "workspace_peak_end":cursor,"ddr_base":DDR_BASE,"output_ddr":external,"output_sram":y,
        "output_nbytes":len(xbytes),"loads":loads,"tensors":tensors,
    })
