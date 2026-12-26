"""Pack signed INT16 logits and return stable signed Q14 probabilities."""
from __future__ import annotations
from decimal import Decimal,localcontext
import struct
from python.tools.compile_block import DDR_BASE,GUARD,UCODE_BASE,OP_LOAD,OP_STORE,OP_END,Instruction,PackedProgram

OP_SOFTMAX16=0x13

with localcontext() as ctx:
    ctx.prec=60
    EXP_TABLE=tuple(int((Decimal(1<<24)*(-Decimal(i)/16).exp()).to_integral_value()) for i in range(257))

def round_ratio(n,d):
    q,r=divmod(n,d)
    return q+int(2*r>d or (2*r==d and q&1))

def reference_softmax16(input_codes,frac,rows=1,visible_prefix=0,causal=False):
    n=len(input_codes)//rows
    out=[]
    visible=visible_prefix or n
    for r in range(rows):
        row=input_codes[r*n:(r+1)*n]
        maximum=max(row[:visible]);terms=[]
        for val in row[:visible]:
            delta=maximum-val
            q8=delta<<(8-frac) if frac<=8 else round_ratio(delta,1<<(frac-8))
            if q8>=4096:terms.append(0)
            else:
                i,j=divmod(q8,16)
                terms.append(round_ratio(EXP_TABLE[i]*(16-j)+EXP_TABLE[i+1]*j,16))
        total=sum(terms)
        out.extend(round_ratio(t<<14,total) for t in terms)
        out.extend([0]*(n-visible))
        if causal:visible=min(n,visible+1)
    return out

def compile_precision_softmax(input_codes,frac,rows=1,visible_prefix=0,causal=False,
                              in_place=False,odd_addresses=False,memory_word_bytes=32,ucode_base=UCODE_BASE):
    if type(rows) is not int or rows<1 or len(input_codes)%rows:
        raise ValueError("invalid row shape")
    n=len(input_codes)//rows
    if not 1<=n<=64 or rows>65535 or len(input_codes)*2>65535:
        raise ValueError("unsupported shape")
    if type(frac) is not int or not -16<=frac<=16 or type(visible_prefix) is not int or not 0<=visible_prefix<=n:
        raise ValueError("invalid frac or visible prefix")
    if any(type(v) is not int or not -32768<=v<=32767 for v in input_codes):
        raise ValueError("signed INT16 required")
    if memory_word_bytes not in (8,16,32) or type(ucode_base) is not int or not 0x1000<=ucode_base<=0xfff0 or ucode_base%16:
        raise ValueError("invalid memory configuration")
    raw=struct.pack(f"<{len(input_codes)}h",*input_codes)
    sram=bytearray(65536);ddr=bytearray([GUARD]);tensors={};ins=[];loads=[]
    cursor=0x100;align=max(16,memory_word_bytes)
    def reserve(name):
        nonlocal cursor
        addr=cursor+int(odd_addresses)
        if addr+len(raw)>=ucode_base:raise ValueError("workspace exceeded")
        sram[addr-1:addr+len(raw)+1]=bytes([GUARD])*(len(raw)+2)
        cursor=(addr+len(raw)+2+align-1)&~(align-1)
        tensors[name]={"sram":addr,"nbytes":len(raw),"shape":[rows,n],"guarded":True}
        return addr
    x=reserve("output" if in_place else "input")
    y=x if in_place else reserve("output")
    ddr.extend(bytes([GUARD])*((x-DDR_BASE-len(ddr))&(memory_word_bytes-1)))
    ext=DDR_BASE+len(ddr);ddr.extend(raw);loads.append([ext,len(raw)])
    ins.append(Instruction(OP_LOAD,dst=x,src0=ext&65535,m=len(raw),imm=ext>>16))
    ins.append(Instruction(OP_SOFTMAX16,frac&255,dst=y,src0=x,m=rows,n=n,k=visible_prefix,imm=int(causal)))
    ddr.append(GUARD);out=DDR_BASE+len(ddr);ddr.extend(bytes([GUARD])*(len(raw)+1))
    ins.append(Instruction(OP_STORE,dst=out&65535,src0=y,m=len(raw),imm=out>>16));ins.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in ins)
    if ucode_base+len(program)>65536:raise ValueError("microcode exceeded")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-softmax16-v1","rows":rows,"dim":n,"frac":frac,"output_frac":14,
        "visible_prefix":visible_prefix,"causal":causal,"in_place":in_place,
        "memory_word_bytes":memory_word_bytes,"ucode_base":ucode_base,"instruction_count":len(ins),
        "workspace_peak_end":cursor,"ddr_base":DDR_BASE,"output_ddr":out,"output_sram":y,
        "output_nbytes":len(raw),"loads":loads,"tensors":tensors})
