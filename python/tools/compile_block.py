"""Compile pre-quantized Q4 transformer blocks for the actual RTL ISA.

This is separate from the legacy per-tensor floating-point demo pack. No model
inference happens here: the output is a boot SRAM image and external DDR bytes.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import math
import struct

UCODE_BASE = 0xF600
DDR_BASE = 0x12340003
GUARD = 0xA5
OP_LOAD, OP_STORE, OP_GEMM, OP_SOFTMAX, OP_LN, OP_GELU, OP_ADD, OP_MUL, OP_COPY, OP_COPY2D, OP_END = 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 255


@dataclass(frozen=True)
class Instruction:
    opcode: int
    flags: int = 0
    dst: int = 0
    src0: int = 0
    src1: int = 0
    m: int = 0
    n: int = 0
    k: int = 0
    imm: int = 0

    def pack(self) -> bytes:
        return struct.pack("<BB7H", self.opcode, self.flags, self.dst, self.src0,
                           self.src1, self.m, self.n, self.k, self.imm)


@dataclass
class PackedProgram:
    program: bytes
    sram: bytes
    ddr: bytes
    manifest: dict

    def write(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "program.bin").write_bytes(self.program)
        (path / "sram.bin").write_bytes(self.sram)
        (path / "ddr.bin").write_bytes(self.ddr)
        (path / "layout.json").write_text(json.dumps(self.manifest, indent=2) + "\n")


def _qbytes(values, count: int, name: str) -> bytes:
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{name}: expected {count} flat signed INT8 codes")
    if any(type(x) is not int or not -128 <= x <= 127 for x in values):
        raise ValueError(f"{name}: values must be signed INT8 codes")
    return bytes(x & 255 for x in values)


def compile_blocks(tokens: int, hidden: int, ffn: int, input_codes: list[int],
                   blocks: list[dict], heads: int = 1, residual_frac: int = 4, lm_head: dict | None = None, ucode_base: int = UCODE_BASE,
                   reuse_workspace: bool = False, audit_layers: bool = False,
                   compact_workspace: bool = False, strided_heads: bool = False,
                   kv_cache: list[dict] | None = None, align_ddr: bool = False,
                   stream_projections: bool = False, memory_word_bytes: int = 8,
                   architecture: str = 'gpt2', kv_heads: int | None = None,
                   rope_theta: float = 10000.0) -> PackedProgram:
    """Compile one or more sequential pre-norm causal transformer blocks.

    Q4 matrix weights are row-major [input, output]; gamma/beta and optional
    projection biases are Q4. Head width must be 1,4,16,64 (exact shift for
    1/sqrt(head_width)). Default mode retains all tensors in distinct guarded
    SRAM ranges. In reuse mode scratch is disjoint only within each scope;
    the last residual is persistent, and audit_layers optionally snapshots
    each layer output before its scratch is recycled. An optional per-layer
    K/V cache contains flat signed row-major projection codes from earlier
    RTL launches. Empty entries perform prefill; nonempty entries accept a
    single new token and attend over at most 16 total positions.
    """
    if architecture not in ('gpt2','llama'):
        raise ValueError('architecture must be gpt2 or llama')
    llama = architecture == 'llama'
    if type(reuse_workspace) is not bool or type(audit_layers) is not bool or (audit_layers and not reuse_workspace):
        raise ValueError("audit_layers requires reuse_workspace; both must be booleans")
    if type(memory_word_bytes) is not int or memory_word_bytes not in (8,16,32):
        raise ValueError("memory_word_bytes must be 8, 16 or 32")
    alloc_align=max(16,memory_word_bytes)
    if type(align_ddr) is not bool:
        raise ValueError("align_ddr must be boolean")
    if type(strided_heads) is not bool:
        raise ValueError("strided_heads must be boolean")
    if type(stream_projections) is not bool or (stream_projections and not (compact_workspace and reuse_workspace)):
        raise ValueError("streamed projections require compact reusable workspace")
    if type(compact_workspace) is not bool or (compact_workspace and not reuse_workspace):
        raise ValueError("compact_workspace requires reuse_workspace")
    if any(type(x) is not int for x in (tokens, hidden, ffn, heads)):
        raise ValueError("dimensions must be integers")
    if not 1 <= tokens <= 16 or not 1 <= hidden <= 64 or not 1 <= ffn <= 65535:
        raise ValueError("unsupported shape: tokens 1..16, hidden 1..64, FFN positive")
    if not 1 <= heads <= hidden or hidden % heads or hidden // heads not in (1, 4, 16, 64):
        raise ValueError("heads must divide hidden, with head width 1/4/16/64")
    if kv_heads is None: kv_heads = heads
    if type(kv_heads) is not int or kv_heads < 1 or heads % kv_heads or (not llama and kv_heads != heads):
        raise ValueError('K/V heads must divide query heads; GQA is Llama-only')
    head_width = hidden // heads
    kv_width = kv_heads * head_width
    if llama and (residual_frac != 4 or head_width < 2 or not isinstance(rope_theta,(int,float)) or not math.isfinite(rope_theta) or rope_theta <= 0):
        raise ValueError('Llama requires Q4, even supported head width, positive finite rope_theta')
    past = 0
    if kv_cache is not None:
        if not reuse_workspace or not isinstance(kv_cache, list) or len(kv_cache) != len(blocks):
            raise ValueError("K/V cache requires one entry per layer and reusable workspace")
        for i, entry in enumerate(kv_cache):
            if not isinstance(entry, dict) or set(entry) != {"K", "V"}:
                raise ValueError("cache entries require K and V")
            if not isinstance(entry["K"], list) or len(entry["K"]) % kv_width:
                raise ValueError("cache must consist of complete K/V-width rows")
            n = len(entry["K"]) // kv_width
            if i == 0:
                past = n
            if n != past:
                raise ValueError("all layers must have the same cache length")
            for key in ("K", "V"):
                _qbytes(entry[key], past*kv_width, "cache "+key)
        if past and tokens != 1:
            raise ValueError("cached decode accepts exactly one new token")
        if past + tokens > 16:
            raise ValueError("K/V cache context exceeds 16")
    context_tokens = past + tokens
    head_width = hidden // heads
    if type(residual_frac) is not int or residual_frac not in (4,10,11):
        raise ValueError("residual_frac must be 4, 10 or 11")
    proj_frac = 4 if residual_frac == 4 else 10
    ln_format = {4:0,10:1,11:2}[residual_frac] | (4 if llama else 0)
    if type(ucode_base) is not int or not 0x1000 <= ucode_base <= 0xFFF0 or ucode_base % 16:
        raise ValueError("ucode_base must be aligned within SRAM0 (0x1000..0xFFF0)")
    if not blocks:
        raise ValueError("at least one block required")
    if max(tokens * ffn, hidden * ffn, tokens * hidden) > ucode_base:
        raise ValueError("tensor does not fit in SRAM")
    instructions: list[Instruction] = []
    sram = bytearray(65536)
    ddr = bytearray([GUARD])
    tensors = {}
    loads = []
    alignment_padding = 0
    next_addr = 0x100
    peak_end = next_addr
    scope = "input"
    audits = []
    cache_outputs = []
    external_checks = []
    head_active = False
    matrix_capacity = max(hidden*hidden,hidden*ffn)
    logit_shift = 2*proj_frac-4 + (head_width.bit_length() - 1) // 2

    def reserve(count,name):
        nonlocal next_addr, peak_end
        addr=next_addr
        if not 0<count<=65535 or addr+count>=ucode_base:
            raise ValueError(f"{name}: SRAM allocation exceeds workspace")
        next_addr=(addr+count+2+alloc_align-1)&~(alloc_align-1)
        peak_end=max(peak_end,addr+count+1)
        sram[addr-1:addr+count+1]=bytes([GUARD])*(count+2)
        return addr

    def append_load_payload(payload, dest):
        nonlocal alignment_padding
        if align_ddr:
            # Match DDR and SRAM byte lanes; wide beats can then commit
            # in one SRAM word. Padding is outside every DMA interval.
            pad=(dest-DDR_BASE-len(ddr))&(memory_word_bytes-1)
            ddr.extend(bytes([GUARD])*pad)
            alignment_padding+=pad
        ext=DDR_BASE+len(ddr)
        ddr.extend(payload)
        return ext

    def allocate(name, shape, values=None, probability=False, weight_scale=None, frac=4, matrix_slot=None):
        count = math.prod(shape)
        if matrix_slot is None:
            addr=reserve(count,name)
        else:
            if not 0<count<=matrix_capacity or values is None:
                raise ValueError("invalid temporary matrix payload")
            addr=matrix_slot
        record = {"sram": addr, "shape": list(shape), "nbytes": count,
                  "scale": "1/127" if probability else f"1/{2**frac}"}
        if weight_scale is not None:
            record["scale"] = f"{weight_scale[0]}/2^{weight_scale[1]}"
            record["requant"] = list(weight_scale)
        if reuse_workspace:
            record["scope"] = scope
            record["retained"] = False
        if compact_workspace and (matrix_slot is not None or head_active):
            record["temporary"] = "matrix" if matrix_slot is not None else "attention_head"
        tensors[name] = record
        if values is not None:
            payload = _qbytes(values, count, name)
            ext = append_load_payload(payload,addr)
            record["ddr"] = ext
            instructions.append(Instruction(OP_LOAD, dst=addr, src0=ext & 65535,
                                            m=count, imm=ext >> 16))
            loads.append([ext, count])
        return addr

    def gemm(name, a, b, m, n, k, multiplier=1, shift=4, transpose=False, frac=4):
        out = allocate(name, (m, n),frac=frac)
        instructions.append(Instruction(OP_GEMM, 3 if transpose else 2, out, a, b,
                                        m, n, k, (multiplier << 8) | shift))
        return out

    def add(name, a, b, width, frac=4, dst=None):
        if dst is None:
            out = allocate(name, (tokens, width),frac=frac)
        else:
            # The persistent residual is dead after residual1; both ADD
            # sources reside in distinct scratch ranges, so overwrite it.
            out = dst
            tensors[name] = {"sram": dst, "shape": [tokens,width],
                             "nbytes": tokens*width, "scale": f"1/{2**frac}",
                             "scope": scope, "retained": False, "persistent": True}
        instructions.append(Instruction(OP_ADD, dst=out, src0=a, src1=b, n=tokens*width))
        return out

    x = allocate("input", (tokens, hidden), input_codes,frac=residual_frac)
    state_addr = x
    scratch_base = next_addr
    for index, block in enumerate(blocks):
        pre = f"block{index}."
        if reuse_workspace:
            next_addr = scratch_base
            scope = pre[:-1]
        # One matrix at a time: DMA → GEMM completes before the next
        # matrix LOAD. Affine and bias vectors keep independent storage.
        matrix_slot=reserve(matrix_capacity,pre+"matrix_slot") if compact_workspace else None
        scales = block.get("weight_scales", {})
        if not isinstance(scales, dict) or set(scales) - ({"wq","wk","wv","wo","w1","w2"} | ({"w_up"} if llama else set())):
            raise ValueError(f"{pre}weight_scales: unknown matrix")
        for name, pair in scales.items():
            if not isinstance(pair,(list,tuple)) or len(pair)!=2 or any(type(x) is not int for x in pair) or not 1<=pair[0]<=255 or not 0<=pair[1]<=62:
                raise ValueError(f"{pre}{name}: expected positive uint8 multiplier and shift 0..62")

        def weight(name, shape):
            if name not in block:
                raise ValueError(f"missing {pre}{name}")
            return allocate(pre+name, shape, block[name], weight_scale=scales.get(name),
                            matrix_slot=matrix_slot if len(shape)==2 else None)

        def norm(name, a, gamma, beta):
            g = weight(gamma, (hidden,))
            b = allocate(pre+beta,(hidden,),[0]*hidden) if llama else weight(beta,(hidden,))
            out = allocate(pre+name, (tokens, hidden))
            instructions.append(Instruction(OP_LN, ln_format, dst=out, src0=a, src1=g,
                                            m=tokens, n=hidden, imm=b))
            return out

        def project(name, a, wname, bname, in_width, out_width, in_frac=4, out_frac=4):
            # Single-token linear projections can load the same exact
            # logical matrix in transposed physical order. These compact
            # workspace weight slots are temporary, not audited outputs.
            stream = (stream_projections and tokens==1 and
                      8<=in_width<=64 and in_width%8==0 and a%8==0 and
                      matrix_slot is not None and matrix_slot%8==0)
            if stream:
                values=block[wname]
                _qbytes(values,in_width*out_width,pre+wname)
                transposed=[values[i*out_width+j] for j in range(out_width) for i in range(in_width)]
                w=allocate(pre+wname,(out_width,in_width),transposed,
                           weight_scale=scales.get(wname),matrix_slot=matrix_slot)
                tensors[pre+wname]["logical_shape"]=[in_width,out_width]
                tensors[pre+wname]["storage"]="transposed"
            else:
                w = weight(wname, (in_width, out_width))
            multiplier, shift = scales.get(wname, (1,4))
            # Requant code scale = weight scale * 2^(out_frac-in_frac).
            shift += in_frac-out_frac
            if shift<0:
                multiplier <<= -shift
                shift=0
            if multiplier>255 or shift>62:
                raise ValueError(f"{pre}{name}: requant multiplier/shift not representable")
            out = gemm(pre+name, a, w, tokens, out_width, in_width, multiplier, shift,transpose=stream,frac=out_frac)
            if bname in block:
                bias = block[bname]
                _qbytes(bias, out_width, pre+bname)
                b = allocate(pre+bname, (tokens, out_width), list(bias)*tokens,frac=out_frac)
                out = add(pre+name+"_bias", out, b, out_width,out_frac)
            return out

        n = norm("ln1", x, "g1", "b1")
        q = project("Q", n, "wq", "bq", hidden, hidden,out_frac=proj_frac)
        k = project("K", n, "wk", "bk", hidden, kv_width,out_frac=proj_frac)
        v = project("V", n, "wv", "bv", hidden, kv_width,out_frac=proj_frac)
        if llama:
            # Positions and rotary coefficients are host-generated constants,
            # never activations. Rotate each Q/K head on RTL before cache append.
            half=head_width//2
            rotated_q=allocate(pre+"rotated_Q",(tokens,hidden),frac=proj_frac)
            rotated_k=allocate(pre+"rotated_K",(tokens,kv_width),frac=proj_frac)
            def coefficients(pos,width):
                coeff=[0]*(width*width)
                for start in range(0,width,head_width):
                    for i in range(half):
                        phi=pos*rope_theta**(-2*i/head_width)
                        c=round(64*math.cos(phi)); t=round(64*math.sin(phi))
                        lo=start+i; hi=lo+half
                        coeff[lo*width+lo]=c
                        coeff[lo*width+hi]=t
                        coeff[hi*width+lo]=-t
                        coeff[hi*width+hi]=c
                return coeff
            for row in range(tokens):
                pos=past+row
                # One block-diagonal constant matrix per token row. Reuse
                # the existing matrix workspace, reducing program size;
                # equal head counts share the same Q/K coefficient load.
                coef=allocate(pre+f"rope_coefQ{pos}",(hidden,hidden),coefficients(pos,hidden),frac=6,matrix_slot=matrix_slot)
                instructions.append(Instruction(OP_GEMM,2,dst=rotated_q+row*hidden,src0=q+row*hidden,src1=coef,m=1,n=hidden,k=hidden,imm=0x0106))
                if kv_width!=hidden:
                    coef=allocate(pre+f"rope_coefK{pos}",(kv_width,kv_width),coefficients(pos,kv_width),frac=6,matrix_slot=matrix_slot)
                instructions.append(Instruction(OP_GEMM,2,dst=rotated_k+row*kv_width,src0=k+row*kv_width,src1=coef,m=1,n=kv_width,k=kv_width,imm=0x0106))
            q=rotated_q
            k=rotated_k
        if kv_cache is not None:
            def cache_projection(key, current):
                # Old projection bytes come exclusively from DDR. Append the
                # newly computed row(s) on chip, then export the complete
                # guarded cache so the next launch can reuse actual RTL bytes.
                combined = current
                if past:
                    combined = allocate(pre+"cache_"+key, (context_tokens,kv_width),frac=proj_frac)
                    payload = _qbytes(kv_cache[index][key],past*kv_width,pre+"cache_"+key)
                    ext = append_load_payload(payload,combined)
                    tensors[pre+"cache_"+key]["past_ddr"]=ext
                    tensors[pre+"cache_"+key]["past_nbytes"]=len(payload)
                    instructions.append(Instruction(OP_LOAD,dst=combined,src0=ext&65535,m=len(payload),imm=ext>>16))
                    loads.append([ext,len(payload)])
                    instructions.append(Instruction(OP_COPY,dst=combined+len(payload),src0=current,n=tokens*kv_width))
                count = context_tokens*kv_width
                ddr.append(GUARD)
                ext = DDR_BASE+len(ddr)
                ddr.extend(bytes([GUARD])*(count+1))
                instructions.append(Instruction(OP_STORE,dst=ext&65535,src0=combined,m=count,imm=ext>>16))
                entry = {"tensor":pre+"cache_"+key,"ddr":ext,"nbytes":count}
                cache_outputs.append(entry)
                external_checks.append(entry | {"cache": True})
                return combined
            k = cache_projection("K", k)
            v = cache_projection("V", v)
        def attention(prefix, q_head, k_head, v_head):
            logits = gemm(prefix+"logits", q_head, k_head, tokens, context_tokens, head_width,
                          shift=logit_shift, transpose=True)
            p = allocate(prefix+"prob", (tokens, context_tokens), probability=True)
            # A single new query can see the entire cached prefix including
            # its own key. Full prefill still uses the causal mask.
            instructions.append(Instruction(OP_SOFTMAX, int(not past), p, logits, m=tokens, n=context_tokens))
            return gemm(prefix+"context", p, v_head, tokens, head_width, context_tokens, 129, 14,frac=proj_frac)

        if heads == 1:
            context = attention(pre, q, k, v)
        else:
            # Full Q/K/V projections are row-major M×D, so gather the
            # contiguous head slice of each token row into M×head_width.
            context = allocate(pre+"context", (tokens, hidden),frac=proj_frac)
            head_base=next_addr
            for head in range(heads):
                if compact_workspace:
                    next_addr=head_base
                    head_active=True
                hp = f"{pre}head{head}."
                offset = head * head_width
                def gather(name, src, rows, width, start):
                    out = allocate(hp+name, (rows, head_width),frac=proj_frac)
                    if strided_heads:
                        instructions.append(Instruction(OP_COPY2D,dst=out,src0=src+start,
                                                        m=rows,n=head_width,k=width,imm=head_width))
                    else:
                        for row in range(rows):
                            instructions.append(Instruction(OP_COPY, dst=out+row*head_width,
                                                            src0=src+row*width+start, n=head_width))
                    return out
                kv_offset=(head//(heads//kv_heads))*head_width
                qh = gather("Q",q,tokens,hidden,offset)
                kh = gather("K",k,context_tokens,kv_width,kv_offset)
                vh = gather("V",v,context_tokens,kv_width,kv_offset)
                ch = attention(hp, qh, kh, vh)
                # Scatter back into the contiguous M×D concatenation buffer.
                if strided_heads:
                    instructions.append(Instruction(OP_COPY2D,dst=context+offset,src0=ch,
                                                    m=tokens,n=head_width,k=head_width,imm=hidden))
                else:
                    for row in range(tokens):
                        instructions.append(Instruction(OP_COPY, dst=context+row*hidden+offset,
                                                        src0=ch+row*head_width, n=head_width))
            head_active=False
        proj = project("proj", context, "wo", "bo", hidden, hidden,proj_frac,residual_frac)
        residual = add(pre+"residual1", proj, x, hidden,residual_frac)
        n2 = norm("ln2", residual, "g2", "b2")
        expand = project("expand", n2, "w1", "bf1", hidden, ffn,out_frac=proj_frac)
        gelu = allocate(pre+"gelu", (tokens, ffn),frac=proj_frac)
        instructions.append(Instruction(OP_GELU, int(proj_frac==10) | (2 if llama else 0), dst=gelu, src0=expand, n=tokens*ffn))
        if llama:
            up = project("up", n2, "w_up", "b_up", hidden, ffn,out_frac=proj_frac)
            gated=allocate(pre+"gated",(tokens,ffn),frac=proj_frac)
            instructions.append(Instruction(OP_MUL,1,dst=gated,src0=gelu,src1=up,n=tokens*ffn))
            gelu=gated
        contract = project("contract", gelu, "w2", "bf2", ffn, hidden,proj_frac,residual_frac)
        x = add(pre+"output", residual, contract, hidden,residual_frac,
                dst=state_addr if reuse_workspace else None)
        if audit_layers:
            # Optional exact layer snapshots, isolated from model weights
            # and final output by DDR guards. No audit traffic in normal mode.
            n=tokens*hidden
            ddr.append(GUARD)
            ext=DDR_BASE+len(ddr)
            ddr.extend(bytes([GUARD])*(n+1))
            instructions.append(Instruction(OP_STORE,dst=ext&65535,src0=x,m=n,imm=ext>>16))
            audits.append({"tensor":pre+"output","ddr":ext,"nbytes":n})
            external_checks.append(audits[-1])

    output_count=tokens*hidden
    head_layout=None
    if lm_head is None:
        ddr.append(GUARD)
        external_out=DDR_BASE+len(ddr)
        ddr.extend(bytes([GUARD])*(output_count+1))
        instructions.append(Instruction(OP_STORE,dst=external_out&65535,src0=x,
                                        m=output_count,imm=external_out>>16))
    else:
        if reuse_workspace:
            next_addr = scratch_base
            scope = "final"
        rows=lm_head.get("vocab")
        tile=lm_head.get("tile_rows",8192)
        scale=lm_head.get("weight_scale")
        if type(rows) is not int or rows<1 or type(tile) is not int or not 1<=tile<=16383:
            raise ValueError("invalid vocabulary or tile size")
        if not isinstance(scale,(list,tuple)) or len(scale)!=2 or any(type(v) is not int for v in scale) or not 1<=scale[0]<=255 or not 0<=scale[1]<=62:
            raise ValueError("LM head weight_scale must be [positive uint8 multiplier, shift 0..62]")
        greedy=lm_head.get("greedy",False)
        if type(greedy) is not bool or (greedy and rows>65536):
            raise ValueError("greedy head requires a boolean mode and at most 65536 tokens")
        prefetch=lm_head.get("prefetch",False)
        if type(prefetch) is not bool or (prefetch and not greedy):
            raise ValueError("Vocabulary prefetch requires boolean flag and greedy head")
        weights=_qbytes(lm_head.get("weights"),rows*hidden,"lm_head.weights")
        tile=min(tile,rows)
        if tile*hidden>65535:
            raise ValueError("LM head tile weight DMA count exceeds 16 bits")
        g=allocate("final.gamma",(hidden,),lm_head.get("gamma"))
        b=allocate("final.beta",(hidden,),[0]*hidden if llama else lm_head.get("beta"))
        if lm_head.get("gamma") is None or (not llama and lm_head.get("beta") is None):
            raise ValueError("final LayerNorm affine parameters required")
        normed=allocate("final.norm",(1,hidden))
        instructions.append(Instruction(OP_LN,ln_format,dst=normed,src0=x+(tokens-1)*hidden,src1=g,m=1,n=hidden,imm=b))
        w=allocate("final.weight_scratch",(tile,hidden),weight_scale=scale)
        slots=[w]
        if prefetch and rows>tile:
            slots.append(allocate("final.weight_scratch_alt",(min(tile,rows-tile),hidden),weight_scale=scale))
        name="final.token" if greedy else "final.logit_scratch"
        logits=allocate(name,(4,) if greedy else (tile,4))
        tensors[name]["dtype"]="uint32_le" if greedy else "int32_le"
        tensors[name]["scale"]="1" if greedy else f"{scale[0]}/2^{scale[1]+4}"
        # The default preserves the original contiguous vocabulary layout.
        # Aligned mode independently pads each tile (even irregular row
        # widths/partial tiles), keeping each payload byte-identical.
        tile_addrs={}
        if align_ddr:
            for start in range(0,rows,tile):
                slot=slots[(start//tile)%len(slots)]
                end=min(rows,start+tile)
                tile_addrs[start]=append_load_payload(weights[start*hidden:end*hidden],slot)
            weight_ddr=tile_addrs[0]
        else:
            weight_ddr=DDR_BASE+len(ddr)
            ddr.extend(weights)
        ddr.append(GUARD)
        external_out=DDR_BASE+len(ddr)
        output_count=4 if greedy else rows*4
        ddr.extend(bytes([GUARD])*(output_count+1))
        def load_vocab(start, slot, early=False):
            n=min(tile,rows-start)
            wa=tile_addrs[start] if align_ddr else weight_ddr+start*hidden
            instructions.append(Instruction(OP_LOAD,int(early),dst=slot,src0=wa&65535,m=n*hidden,imm=wa>>16))
            loads.append([wa,n*hidden])

        for start in range(0,rows,tile):
            n=min(tile,rows-start)
            slot=slots[(start//tile)%len(slots)]
            oa=external_out+start*4
            # First load is blocking; each preceding GEMM supplies the
            # next buffered tile through its opt-in following LOAD.
            if not prefetch or start==0:
                load_vocab(start,slot)
            if greedy:
                more=start+n<rows
                flags=1|8|(16 if start==0 else 0)|(0 if more else 32)|(64 if prefetch and more else 0)
                instructions.append(Instruction(OP_GEMM,flags,logits,normed,slot,1,n,hidden,start))
                if prefetch and more:
                    load_vocab(start+n,slots[((start//tile)+1)%len(slots)],True)
            else:
                instructions.append(Instruction(OP_GEMM,1,logits,normed,slot,1,n,hidden))
                instructions.append(Instruction(OP_STORE,dst=oa&65535,src0=logits,m=n*4,imm=oa>>16))
        if greedy:
            instructions.append(Instruction(OP_STORE,dst=external_out&65535,src0=logits,m=4,imm=external_out>>16))
        head_layout={"vocab":rows,"tile_rows":tile,"weight_ddr":weight_ddr,"weight_scale":list(scale),
                     "output_dtype":"uint32_le" if greedy else "int32_le","greedy":greedy,"logit_scale":f"{scale[0]}/2^{scale[1]+4}"}
        if prefetch:head_layout["prefetch"]=True
        if align_ddr:head_layout["weight_tile_ddr"]=[[start,addr] for start,addr in tile_addrs.items()]
        x=logits
    if reuse_workspace:
        final_block=f"block{len(blocks)-1}"
        # Only final scope and final persistent residual are live at END.
        # Earlier scope addresses remain historical layout metadata.
        for name, record in tensors.items():
            record["retained"] = (record["scope"] == scope and not record.get("temporary")) or name == final_block+".output"
            # Per-tensor guard bytes in recycled scratch might have been
            # valid payload of an earlier scope; only permanent and outer
            # arena guards are invariant across all scopes.
            record["guarded"] = bool(record.get("persistent",False))
        # scratch data begins after the persistent input guard; the
        # outermost boundary can never be a payload byte in any scope.
        sram[scratch_base-1]=GUARD
        sram[peak_end-1]=GUARD
    instructions.append(Instruction(OP_END))
    program = b"".join(i.pack() for i in instructions)
    if ucode_base + len(program) > len(sram):
        raise ValueError("instruction program exceeds reserved microcode space")
    sram[ucode_base:ucode_base+len(program)] = program
    return PackedProgram(program, bytes(sram), bytes(ddr), {
        "format": "tiny-npu-q4-block-v1", "tokens": tokens, "hidden": hidden, "ffn": ffn,
        "blocks": len(blocks), "heads": heads, "residual_frac": residual_frac, "projection_frac": proj_frac, "ucode_base": ucode_base,
        "instruction_count": len(instructions), "ddr_base": DDR_BASE,
        "output_ddr": external_out, "output_sram": x, "output_nbytes": output_count,
        **({"lm_head":head_layout} if head_layout is not None else {}),
        "loads": loads, "tensors": tensors,
        **({"reuse_workspace": True, "scratch_base": scratch_base,
            "workspace_peak_end": peak_end, "state_sram": state_addr,
            "audit_layers": audits, "workspace_guards": [scratch_base-1,peak_end-1]}
           if reuse_workspace else {}),
        **({"compact_workspace":True,"matrix_slot_bytes":matrix_capacity}
           if compact_workspace else {}),
        **({"strided_heads":True} if strided_heads else {}),
        **({"stream_projections":True} if stream_projections else {}),
        **({"align_ddr":True,"alignment_padding_bytes":alignment_padding} if align_ddr else {}),
        **({"memory_word_bytes":memory_word_bytes} if memory_word_bytes!=8 else {}),
        **({"architecture":"llama","kv_heads":kv_heads,"cache_width":kv_width,"rope_theta":rope_theta} if llama else {}),
        **({"cache_tokens":context_tokens,"past_tokens":past,"cache_outputs":cache_outputs,
            "external_checks":external_checks} if kv_cache is not None else {}),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON input_codes, blocks, tokens, hidden, ffn, optional heads (signed Q4)")
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    compile_blocks(**json.loads(args.spec.read_text())).write(args.outdir)


if __name__ == "__main__":
    main()
