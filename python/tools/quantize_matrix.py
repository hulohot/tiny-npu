"""INT8 weight quantization with representable NPU GEMM scales."""
import math
import numpy as np

def quantize_matrix(x):
    """Symmetric signed INT8 at an exactly representable positive weight scale.

    For Q4 activations in and out, GEMM requant factor equals weight scale.
    Pick the smallest representable scale >= max(abs(weight))/127, avoiding
    clipping and preserving as many codes as possible.
    """
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite matrix")
    ideal=float(np.max(np.abs(x)))/127
    if ideal==0:
        return np.zeros(x.shape,dtype=np.int8),[1,4]
    choices=[]
    for shift in range(63):
        m=math.ceil(math.ldexp(ideal,shift))
        if 1<=m<=255:
            choices.append((math.ldexp(m,-shift),m,shift))
    if not choices:
        raise ValueError("Matrix scale outside representable range")
    scale,m,shift=min(choices)
    return np.clip(np.rint(x/scale),-127,127).astype(np.int8),[m,shift]
