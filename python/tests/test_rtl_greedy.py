"""Offline unit checks for host feedback, tie handling, EOS and limits."""
import struct
import unittest
from python.tools.rtl_greedy_generate import greedy_loop,select_token,select_hardware_token
from python.tools.compile_block import compile_blocks
from python.tests.generate_packed_fixture import make_spec

def raw(*x):return struct.pack("<"+"i"*len(x),*x)

class GreedyTest(unittest.TestCase):
    def test_feedback_and_eos(self):
        seen=[]
        def execute(prefix,index):
            seen.append(prefix)
            return [raw(-4,3,3,0),raw(0,2,-3,4)][index],{"fp64_argmax":0}
        result=greedy_loop([2],5,4,3,execute)
        self.assertEqual(seen,[(2,),(2,1)])
        self.assertEqual(result["generated_tokens"],[1,3])
        self.assertEqual(result["stop_reason"],"eos")
    def test_signed_and_limit(self):
        self.assertEqual(select_token(raw(-2,-1,-1),3),1)
        with self.assertRaises(ValueError):select_token(raw(0),2)
        result=greedy_loop([0,1],3,3,2,lambda p,i:(raw(1,0,-1),{}),context_limit=3)
        self.assertEqual(result["generated_tokens"],[0])
        self.assertEqual(result["stop_reason"],"context_limit")
    def test_hardware_feedback(self):
        seen=[]
        def execute(prefix,index):
            seen.append(prefix)
            return [raw(2),raw(3)][index],{}
        result=greedy_loop([1],4,4,3,execute,hardware=True)
        self.assertEqual(seen,[(1,),(1,2)])
        self.assertEqual(result["generated_tokens"],[2,3])
        for invalid in (b"",raw(-1),raw(4),raw(1,2)):
            with self.assertRaises(ValueError):select_hardware_token(invalid,4)
    def test_layer_workspace(self):
        s=make_spec(8,64,128,4)
        for i,b in enumerate(s["blocks"]):
            if i%2==0:
                del b["bo"];del b["bf1"]
        with self.assertRaisesRegex(ValueError,"SRAM allocation exceeds"):
            compile_blocks(**s,ucode_base=0xe000)
        packed=compile_blocks(**s,ucode_base=0xe000,reuse_workspace=True)
        audit=compile_blocks(**s,ucode_base=0xe000,reuse_workspace=True,audit_layers=True)
        m=packed.manifest
        self.assertEqual(audit.manifest["workspace_peak_end"],m["workspace_peak_end"])
        self.assertEqual(audit.manifest["instruction_count"],m["instruction_count"]+len(s["blocks"]))
        self.assertEqual(len(audit.manifest["audit_layers"]),len(s["blocks"]))
        self.assertEqual(len(m["audit_layers"]),0)
        self.assertEqual(m["output_sram"],m["state_sram"])
        records=m["tensors"]
        for i in range(len(s["blocks"])):
            r=records[f"block{i}.output"]
            self.assertEqual(r["sram"],m["state_sram"])
            self.assertEqual(r["retained"],i==len(s["blocks"])-1)
        self.assertFalse(records["input"]["retained"])
        for scope in {r["scope"] for r in records.values()}:
            ranges=sorted((r["sram"]-1,r["sram"]+r["nbytes"]+1)
                          for r in records.values() if r["scope"]==scope)
            self.assertTrue(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])))
        for r in records.values():
            self.assertLess(r["sram"]+r["nbytes"],m["ucode_base"])
        for invalid in (dict(audit_layers=True),dict(reuse_workspace=1)):
            with self.assertRaises(ValueError):compile_blocks(**make_spec(4,4,8,1),**invalid)
        with self.assertRaisesRegex(ValueError,"instruction program exceeds"):
            compile_blocks(**s,ucode_base=0xfff0,reuse_workspace=True)
    def test_compact_workspace(self):
        s=make_spec(2,64,256,8,16)
        with self.assertRaises(ValueError):
            compile_blocks(**s,reuse_workspace=True,ucode_base=0x8000)
        with self.assertRaises(ValueError):
            compile_blocks(**make_spec(4,4,8,1),compact_workspace=True)
        p=compile_blocks(**s,reuse_workspace=True,compact_workspace=True,ucode_base=0x8000)
        m=p.manifest
        self.assertEqual(m["matrix_slot_bytes"],16384)
        self.assertLess(m["workspace_peak_end"],0x8000)
        records=m["tensors"]
        # At most one matrix is live. Every matrix LOAD is followed by
        # its matching GEMM; no matrix slot aliases affine or activation.
        import struct
        ins=list(struct.iter_unpack("<BB7H",p.program))
        for i in range(8):
            pre=f"block{i}."
            mat=[r for name,r in records.items() if name.startswith(pre) and r.get("temporary")=="matrix"]
            self.assertEqual(len(mat),6)
            self.assertEqual(len({r["sram"] for r in mat}),1)
            slot=mat[0]["sram"]
            for r in mat:
                matches=[j for j,z in enumerate(ins) if z[0]==1 and z[2]==slot and ((z[8]<<16)|z[3])==r["ddr"]]
                self.assertEqual(len(matches),1)
                nxt=ins[matches[0]+1]
                self.assertEqual((nxt[0],nxt[4]),(3,slot))
            for name,r in records.items():
                if name.startswith(pre) and r.get("temporary")!="matrix":
                    self.assertTrue(r["sram"]+r["nbytes"]<=slot or r["sram"]>=slot+m["matrix_slot_bytes"])
            for name in ("Q","K","V","logits","prob","context"):
                self.assertEqual(len({records[f"{pre}head{h}.{name}"]["sram"] for h in range(16)}),1)
        for r in records.values():
            if r.get("temporary"):self.assertFalse(r["retained"])
        small=make_spec(3,8,12,2,2)
        a=compile_blocks(**small,reuse_workspace=True)
        b=compile_blocks(**small,reuse_workspace=True,compact_workspace=True)
        self.assertEqual(a.ddr,b.ddr)
        self.assertEqual(len(a.program),len(b.program))
        self.assertLess(b.manifest["workspace_peak_end"],a.manifest["workspace_peak_end"])
    def test_invalid_base(self):
        s=make_spec(4,4,8,1)
        for base in (0,0xE001,65536):
            with self.assertRaises(ValueError):compile_blocks(**s,ucode_base=base)
        a=compile_blocks(**s);b=compile_blocks(**s,ucode_base=0xE000)
        self.assertEqual(a.program,b.program)
        self.assertEqual(b.sram[0xE000:0xE000+len(b.program)],b.program)
        self.assertEqual(b.manifest["ucode_base"],0xE000)
if __name__=="__main__":
    unittest.main()
