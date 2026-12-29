"""Pack balanced signed-byte, staged 16-bit projection on existing INT8 MACs."""
from __future__ import annotations
from python.tools.compile_block import (
    DDR_BASE, GUARD, UCODE_BASE, OP_LOAD, OP_STORE, OP_GEMM, OP_END,
    Instruction, PackedProgram,
)

OP_COMBINE = 0x0c
OP_COMBINE_SELECT = 0x12
OP_UNPACK12 = 0x14

def split_codes(values, count, name):
    if len(values) != count or any(type(v) is not int or not -32768 <= v <= 32639 for v in values):
        raise ValueError(f"{name}: expected {count} balanced signed codes in [-32768,32639]")
    hi = [(v + 128)//256 for v in values]
    return bytes(h & 255 for h in hi), bytes((v - 256*h)&255 for v,h in zip(values,hi))


def compile_precision_projection(input_codes, weights, outputs, weight_scale=None,
                                 tile_rows=6, memory_word_bytes=32, ucode_base=UCODE_BASE, *, token_base=None, prefetch=False, packed_w12=False):
    """Result is raw signed INT64 or scaled/saturated signed INT16.

    Split values are representation only; each partial dot and the final
    combination are executed by actual numerical RTL in one launch.
    """
    k=len(input_codes)
    if not 1<=k<=4864 or type(outputs) is not int or not 1<=outputs<=4095:
        raise ValueError("unsupported dimensions")
    if type(tile_rows) is not int or tile_rows<1 or memory_word_bytes not in (8,16,32):
        raise ValueError("invalid tile or memory word width")
    if type(ucode_base) is not int or not 0x1000<=ucode_base<=0xfff0 or ucode_base%16:
        raise ValueError("invalid microcode base")
    if token_base is not None and (type(token_base) is not int or token_base<0 or token_base+outputs>2**32 or weight_scale is not None):
        raise ValueError("invalid global token base or requantized selection")
    if weight_scale is not None and (len(weight_scale)!=2 or any(type(v) is not int for v in weight_scale) or not 1<=weight_scale[0]<=255 or not 0<=weight_scale[1]<=47):
        raise ValueError("weight_scale must be [positive uint8 multiplier, shift 0..47]")
    hi,lo=split_codes(input_codes,k,"input")
    wh,wl=split_codes(weights,k*outputs,"weights")
    if packed_w12:
        if prefetch:raise ValueError("packed W12 and prefetch cannot be combined yet")
        if any(not -2048<=v<=2047 for v in weights):raise ValueError("packed W12 requires signed 12-bit codes")
    tile_rows=min(outputs,tile_rows)
    outbytes=8 if weight_scale is None else 2
    output_nbytes=12 if token_base is not None else outbytes*outputs
    sram=bytearray(65536); ddr=bytearray([GUARD])
    instructions=[]; loads=[]; tensors={}
    cursor=0x100;align=max(16,memory_word_bytes)
    def reserve(name,count):
        nonlocal cursor
        addr=cursor
        if addr+count>=ucode_base:raise ValueError(f"{name}: SRAM workspace exceeded")
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        cursor=(addr+count+2+align-1)&~(align-1)
        tensors[name]={"sram":addr,"nbytes":count,"shape":[count],"guarded":True}
        return addr
    def load(addr,payload,early=False):
        pad=(addr-DDR_BASE-len(ddr))&(memory_word_bytes-1)
        ddr.extend(bytes([GUARD])*pad)
        ext=DDR_BASE+len(ddr);ddr.extend(payload)
        instructions.append(Instruction(OP_LOAD,int(early),dst=addr,src0=ext&65535,m=len(payload),imm=ext>>16))
        loads.append([ext,len(payload)])
    xh=reserve("input_hi",k);load(xh,hi)
    xl=reserve("input_lo",k);load(xl,lo)
    y=reserve("output",output_nbytes)
    partial=reserve("partials",16*tile_rows)
    # Keep the old single-slot layout byte-for-byte by default. The
    # opt-in path loads the next plane while the current GEMM reads an
    # independent, word-aligned physical slot.
    high_slot=reserve("weight_scratch_hi",tile_rows*k) if prefetch or packed_w12 else None
    slot=reserve("weight_scratch",tile_rows*k)
    if high_slot is None:high_slot=slot
    if prefetch:load(high_slot,wh[:min(tile_rows,outputs)*k])
    for start in range(0,outputs,tile_rows):
        n=min(tile_rows,outputs-start)
        # Plane stride stays tile_rows*4, even for a short output tile.
        stride=tile_rows*4
        if packed_w12:
            # Raw signed high nibble and signed low byte. RTL adds low-byte
            # sign carry to reproduce the balanced high byte exactly.
            codes=weights[start*k:(start+n)*k]
            rawhi=[(v>>8)&15 for v in codes]
            packed=bytes(rawhi[i]|((rawhi[i+1] if i+1<len(rawhi) else 0)<<4) for i in range(0,len(rawhi),2))
            load(slot,wl[start*k:(start+n)*k]);load(high_slot,packed)
            instructions.append(Instruction(OP_UNPACK12,dst=high_slot,src0=high_slot,src1=slot,n=n*k))
        elif not prefetch:load(high_slot,wh[start*k:(start+n)*k])
        instructions.append(Instruction(OP_GEMM,1,dst=partial,src0=xh,src1=high_slot,m=1,n=n,k=k))
        instructions.append(Instruction(OP_GEMM,0x41 if prefetch else 1,dst=partial+2*stride,src0=xl,src1=high_slot,m=1,n=n,k=k))
        if not packed_w12:load(slot,wl[start*k:(start+n)*k],early=prefetch)
        instructions.append(Instruction(OP_GEMM,1,dst=partial+stride,src0=xh,src1=slot,m=1,n=n,k=k))
        more=start+n<outputs
        instructions.append(Instruction(OP_GEMM,0x41 if prefetch and more else 1,dst=partial+3*stride,src0=xl,src1=slot,m=1,n=n,k=k))
        if prefetch and more:
            nxt=start+n
            load(high_slot,wh[nxt*k:min(nxt+tile_rows,outputs)*k],early=True)
        if token_base is None:
            instructions.append(Instruction(OP_COMBINE,int(weight_scale is not None),dst=y+outbytes*start,
                                            src0=partial,n=n,k=stride,
                                            imm=0 if weight_scale is None else (weight_scale[0]<<8)|weight_scale[1]))
        else:
            token=token_base+start
            flags=(0x10 if start==0 else 0)|(0x20 if start+n==outputs else 0)
            instructions.append(Instruction(OP_COMBINE_SELECT,flags,dst=y,src0=partial,
                                            m=token>>16,n=n,k=stride,imm=token&65535))
    ddr.append(GUARD)
    external=DDR_BASE+len(ddr)
    ddr.extend(bytes([GUARD])*(output_nbytes+1))
    instructions.append(Instruction(OP_STORE,dst=external&65535,src0=y,m=output_nbytes,imm=external>>16))
    instructions.append(Instruction(OP_END))
    program=b"".join(i.pack() for i in instructions)
    if ucode_base+len(program)>65536:raise ValueError("microcode exceeds SRAM")
    sram[ucode_base:ucode_base+len(program)]=program
    return PackedProgram(program,bytes(sram),bytes(ddr),{
        "format":"tiny-npu-balanced-precision-projection-v1","input_width":k,"outputs":outputs,
        "tile_rows":tile_rows,"weight_scale":weight_scale,"memory_word_bytes":memory_word_bytes,
        "ucode_base":ucode_base,"instruction_count":len(instructions),"workspace_peak_end":cursor,
        "ddr_base":DDR_BASE,"output_ddr":external,"output_sram":y,"output_nbytes":output_nbytes,
        "prefetch":prefetch,"packed_w12":packed_w12,"token_base":token_base,"output_encoding":"uint32_token_int64_score_le" if token_base is not None else "int64_le" if weight_scale is None else "int16_le",
        "loads":loads,"tensors":tensors,
    })
