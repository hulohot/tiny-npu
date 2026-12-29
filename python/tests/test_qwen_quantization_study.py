"""Model-free regression of the precision quality gate."""
import math
import unittest
import numpy as np

from python.tools.qwen_quantization_study import (
    WEIGHTS, BITS, ObservedInteger, quantize_layer, round_projection, metrics, exact_vector,
)
from python.tools.analyze_qwen_cached_contract import CachedSoftware


class QuantizationStudy(unittest.TestCase):
    def test_same_weight_codes(self):
        rng=np.random.default_rng(2026)
        b={k:rng.normal(size=(7,9)) for k in WEIGHTS}
        x=rng.integers(-13000,13000,size=9,dtype=np.int64)
        for bits in BITS:
            q,deq=quantize_layer(b,bits)
            for k in WEIGHTS:
                codes,m,s=q[id(b[k])]
                self.assertTrue(np.array_equal(deq[k],codes*math.ldexp(m,-s)))
                ref=CachedSoftware().projection("test",x,10,b[k],5,bits)
                got=ObservedInteger(q).projection("test",x,10,b[k],5)
                self.assertTrue(np.array_equal(got,ref))
                self.assertLessEqual(abs(codes).max(),2**(bits-1)-1)

    def test_arithmetic_round_and_clip(self):
        q=np.array([[1],[-1]],dtype=np.int64)
        x=np.array([3],dtype=np.int64)
        self.assertEqual(round_projection(q,x,1,1).tolist(),[2,-1])
        self.assertEqual(round_projection(q,x,2,-1).tolist(),[12,-12])
        with self.assertRaises(ValueError):round_projection(q,x,128,-1)
        e=ObservedInteger({});got=e.projection_codes("saturated",np.array([30000]),np.array([[2],[-2]]),1,0)
        self.assertEqual(got.tolist(),[32767,-32768])
        self.assertEqual(e.stats["saturated"],[2,2,2])

    def test_vector_fast_matches_fraction(self):
        from python.tests.test_precision_vector_rtl import reference
        rng=np.random.default_rng(10)
        a=np.r_[[-32768,32767,-3,-1,0,1,3],rng.integers(-32768,32768,24)]
        b=np.r_[[32767,-32768,1,1,0,1,1],rng.integers(-32768,32768,24)]
        for op in ("add","mul","silu","swiglu"):
            for fa,fb,fy in list(map(tuple,rng.integers(-16,17,(100,3))))+[(-16,-16,16),(16,16,-16),(0,0,-1)]:
                expected=[reference(op,int(x),int(y),int(fa),int(fb),int(fy)) for x,y in zip(a,b)]
                self.assertEqual(exact_vector(op,a,b,int(fa),int(fb),int(fy)).tolist(),expected,(op,fa,fb,fy))

    def test_ranks_and_margin(self):
        p=np.array([1.,3.,2.,0.])
        m=metrics(p,np.array([1.,2.,4.,0.]))
        self.assertEqual((m["token"],m["fp64_token"],m["fp64_rank"]),(2,1,2))
        self.assertEqual(m["reference_margin"],1.)
        self.assertEqual(m["reference_gap_at_selected"],1.)
        self.assertFalse(m["top1"])
        self.assertTrue(metrics(p,p)["top1"])


if __name__=="__main__":unittest.main()
