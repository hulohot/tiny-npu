"""Model-free tests of frozen format validation and autoregressive evidence."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from python.tools.qwen_general import validate_calibration, merge_formats, compare, L, V


DATA=Path(__file__).resolve().parents[2]/"benchmarks/results"


class TestGeneralQwen(unittest.TestCase):
    def test_frozen_calibration(self):
        cal=json.loads((DATA/"qwen_calibration_v1.json").read_text())
        validate_calibration(cal)
        for mutation in ("bad_frac","missing_edge","provenance"):
            c=copy.deepcopy(cal)
            if mutation=="bad_frac":c["layers"][0]["residual"]=17
            elif mutation=="missing_edge":del c["layers"][0]["Q_proj"]
            else:c["model_sha256"]="incorrect"
            with self.assertRaises(ValueError):validate_calibration(c)
        f={"a":8};merge_formats(f,{"a":5,"b":7});self.assertEqual(f,{"a":5,"b":7})
        merge_formats(f,{"a":9});self.assertEqual(f["a"],5)

    def test_evidence_gate(self):
        # Synthetic verification reports; these do not purport to be RTL.
        oracle=dict(model_sha256="model",calibration_sha256="cal",prompt_tokens=[7,8],
                    tokens=[7,8,9],generated_tokens=[9,10],generated_text="test",
                    completed_layers=[],vocabulary=[])
        for pos in range(3):
            for layer in range(L):
                oracle["completed_layers"].append(dict(position=pos,layer=layer,
                    token_id=oracle["tokens"][pos],predecessor_sha256="pred",
                    output_sha256="out",residual_frac=6,cache={"visible_keys":pos+1}))
        for i,t in enumerate(oracle["generated_tokens"]):
            oracle["vocabulary"].append(dict(position=i+1,actual_token=t,actual_score=1,
                final_norm_sha256="norm",count=V))
        actual=copy.deepcopy(oracle)
        for r in actual["completed_layers"]:r["exact_integer"]=True
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"actual.json",Path(d)/"oracle.json"
            b.write_text(json.dumps(oracle));a.write_text(json.dumps(actual));compare(a,b)
            for mutation in ("cache","token","missing_layer","missing_vocab"):
                bad=copy.deepcopy(actual)
                if mutation=="cache":bad["completed_layers"][L]["cache"]["visible_keys"]=1
                elif mutation=="token":bad["tokens"][2]=99
                elif mutation=="missing_layer":bad["completed_layers"].pop()
                else:bad["vocabulary"].pop()
                a.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):compare(a,b)


if __name__=="__main__":unittest.main()
