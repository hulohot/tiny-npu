"""Globally scaled precision vocabulary chunk, exact on-chip signed winner."""
from __future__ import annotations
import struct
from python.tools.compile_block import UCODE_BASE
from python.tools.compile_precision_projection import compile_precision_projection


def compile_precision_vocabulary_chunk(input_codes,weight_codes,outputs,token_base=0,
                                       tile_rows=6,memory_word_bytes=32,ucode_base=UCODE_BASE, *, prefetch=False, packed_w12=False):
    """Same retained tensors and layout as precision projection, output <Iq>.

    Weights must be globally quantized (same scale for every chunk) and
    flattened output-major; each value is representable balanced INT16.
    Token bases are full uint32; each chunk is one packed program.
    """
    return compile_precision_projection(input_codes,weight_codes,outputs,None,tile_rows,
                                        memory_word_bytes,ucode_base,token_base=token_base,prefetch=prefetch,packed_w12=packed_w12)


def reduce_precision_chunk_winners(chunks):
    """Reduce contiguous verified (start,count,12-byte winner) records."""
    best=None;end=None
    for start,count,payload in chunks:
        if type(start) is not int or type(count) is not int or start<0 or count<=0 or start+count>2**32 or (end is not None and start!=end) or len(payload)!=12:
            raise ValueError("invalid precision vocabulary chunk")
        token,score=struct.unpack("<Iq",payload)
        if not start<=token<start+count or not -(1<<47)<=score<(1<<47):
            raise ValueError("winner token/score outside valid range")
        candidate=(score,-token)
        if best is None or candidate>best:best=candidate
        end=start+count
    if best is None:raise ValueError("empty vocabulary")
    return -best[1],best[0]
