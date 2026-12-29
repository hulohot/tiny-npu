"""Model-free regression of the precision quality gate."""
import math
import json
from pathlib import Path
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

    def test_published_studies(self):
        data=Path(__file__).resolve().parents[2]/"benchmarks/results"
        a=json.loads((data/"qwen_quantization_study.json").read_text())
        h=json.loads((data/"qwen_head_precision_study.json").read_text())
        self.assertEqual(a["model_sha256"],h["model_sha256"])
        self.assertEqual((a["completed_steps"],h["completed_steps"]),(2,2))
        held=[p for p in a["prompts"] if p["category"]!="regression"]
        self.assertEqual(len(held),7)
        for p,q in zip(held,h["prompts"],strict=True):
            self.assertEqual(p["prompt_tokens"],q["prompt_tokens"])
            for x,y in zip(p["steps"],q["steps"],strict=True):
                for b in BITS:
                    left=x[f"W{b}_float"];right=y[f"W{b}/W{b}"]
                    for k in ("token","fp64_token","fp64_rank","top1"):
                        self.assertEqual(left[k],right[k])
                    self.assertAlmostEqual(left["logit_cosine"],right["logit_cosine"],places=9)
        for mode,s in a["summary"].items():
            vals=[x[mode] for p in held for x in p["steps"]]
            valid=[x for x in vals if "error" not in x]
            self.assertEqual((s["total"],s["valid"],s["top1"],s["rank_le5"]),
                (len(vals),len(valid),sum(x["top1"] for x in valid),sum(x["fp64_rank"]<=5 for x in valid)))
        sky=next(p for p in a["prompts"] if p["category"]=="regression")
        legacy=json.loads((data/"qwen_general_sky_integer.json").read_text())
        for x,y in zip(sky["steps"],legacy["vocabulary"],strict=True):
            z=x["W12_int16"]
            self.assertEqual((z["token"],z["actual_score"],z["final_norm_sha256"]),(y["actual_token"],y["actual_score"],y["final_norm_sha256"]))

    def test_activation_bucket_fallback(self):
        from python.tools.qwen_activation_calibration_study import fallback_summary
        data=Path(__file__).resolve().parents[2]/"benchmarks/results"
        a=json.loads((data/"qwen_activation_calibration_study.json").read_text())
        self.assertEqual(fallback_summary(a["prompts"]),a["validity_gated_fallback_estimate"])
        # Confirm the speculative fallback is validity-gated, not selected
        # based on FP64 correctness, and remains active after an error.
        yes={"top1":True,"fp64_rank":1,"logit_cosine":1.}
        no={"top1":False,"fp64_rank":3,"logit_cosine":.9}
        rows=[dict(split="diagnostic",steps=[dict(global_=yes,bucketed=no),
                    dict(global_=yes,bucketed={"error":"range"}),dict(global_=no,bucketed=yes)])]
        for s in rows[0]["steps"]:s["global"]=s.pop("global_")
        r=fallback_summary(rows)["diagnostic"]
        self.assertEqual((r["top1"],r["fallbacks"]),(1,2))

    def test_ranks_and_margin(self):
        p=np.array([1.,3.,2.,0.])
        m=metrics(p,np.array([1.,2.,4.,0.]))
        self.assertEqual((m["token"],m["fp64_token"],m["fp64_rank"]),(2,1,2))
        self.assertEqual(m["reference_margin"],1.)
        self.assertEqual(m["reference_gap_at_selected"],1.)
        self.assertFalse(m["top1"])
        self.assertTrue(metrics(p,p)["top1"])


if __name__=="__main__":unittest.main()
