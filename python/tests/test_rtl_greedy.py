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
    def test_research_checkpoint_orientation(self):
        import numpy as np
        from python.tools.pack_tinystories_checkpoint import unpack_block, fp_reference, validate_config
        # Non-symmetric projections catch accidental Conv1D transpose.
        d=4;f=8;p="transformer.h.0."
        state={p+"attn.c_attn.weight":np.arange(d*3*d).reshape(d,3*d)/100,
               p+"attn.c_attn.bias":np.arange(3*d)/20,
               p+"attn.c_proj.weight":np.arange(d*d).reshape(d,d)/50,
               p+"attn.c_proj.bias":np.arange(d)/10,
               p+"mlp.c_fc.weight":np.arange(d*f).reshape(d,f)/75,
               p+"mlp.c_fc.bias":np.arange(f)/10,
               p+"mlp.c_proj.weight":np.arange(f*d).reshape(f,d)/80,
               p+"mlp.c_proj.bias":np.arange(d)/10}
        for i in (1,2):
            state[p+f"ln_{i}.weight"]=np.ones(d)
            state[p+f"ln_{i}.bias"]=np.zeros(d)
        b=unpack_block(state,0,d,f)
        np.testing.assert_array_equal(b["wk"],state[p+"attn.c_attn.weight"][:,d:2*d])
        np.testing.assert_array_equal(b["w2"],state[p+"mlp.c_proj.weight"])
        x=np.array([[.1,-.4,.3,.7],[.8,.2,-.3,.1]])
        wte=np.arange(20).reshape(5,4)/10
        states,out=fp_reference(x,[b],1,wte,np.ones(d),np.zeros(d))
        # Causal first-token state is independent of the second token.
        solo,_=fp_reference(x[:1],[b],1,wte,np.ones(d),np.zeros(d))
        np.testing.assert_allclose(states[0][0],solo[0][0],rtol=1e-12,atol=1e-12)
        self.assertEqual(out.shape,(5,))
        with self.assertRaises(ValueError):validate_config({})
        with self.assertRaises(ValueError):unpack_block(state,0,d,2)
    def test_strided_heads(self):
        import struct
        s=make_spec(8,8,12,2,2)
        a=compile_blocks(**s,ucode_base=0xe000)
        b=compile_blocks(**s,strided_heads=True,ucode_base=0xe000)
        self.assertEqual(a.ddr,b.ddr)
        self.assertEqual(a.manifest["tensors"],b.manifest["tensors"])
        self.assertEqual(a.manifest["instruction_count"]-b.manifest["instruction_count"],4*2*2*(8-1))
        ins=list(struct.iter_unpack("<BB7H",b.program))
        copies=[z for z in ins if z[0]==11]
        self.assertEqual(len(copies),16)
        self.assertTrue(all(z[5]==8 and z[6]==4 and (z[7],z[8]) in ((8,4),(4,8)) for z in copies))
        s=make_spec(8,64,256,8,16)
        with self.assertRaisesRegex(ValueError,"instruction program exceeds"):
            compile_blocks(**s,reuse_workspace=True,compact_workspace=True,ucode_base=0xa800)
        p=compile_blocks(**s,reuse_workspace=True,compact_workspace=True,strided_heads=True,ucode_base=0xa800)
        self.assertLess(p.manifest["workspace_peak_end"],0xa800)
    def test_prefetch_vocab_schedule(self):
        import struct
        from python.tests.generate_packed_fixture import pattern
        spec=make_spec(2,8,12,2,2)
        spec.update(reuse_workspace=True,compact_workspace=True,strided_heads=True,ucode_base=0xe000)
        head=dict(vocab=37,tile_rows=16,weights=pattern(37*8,7),weight_scale=[7,10],
                  gamma=[16]*8,beta=[0]*8,greedy=True)
        spec["lm_head"]=head
        serial=compile_blocks(**spec)
        head["prefetch"]=True
        early=compile_blocks(**spec)
        self.assertEqual(serial.ddr,early.ddr)
        self.assertEqual(serial.manifest["loads"],early.manifest["loads"])
        self.assertEqual(len(serial.program),len(early.program))
        a=early.manifest["tensors"]["final.weight_scratch"]
        b=early.manifest["tensors"]["final.weight_scratch_alt"]
        self.assertLessEqual((a["sram"]+a["nbytes"]+7)//8,b["sram"]//8)
        ins=list(struct.iter_unpack("<BB7H",early.program))
        overlap=[i for i,x in enumerate(ins) if x[0]==3 and x[1]&64]
        self.assertEqual(len(overlap),2)
        for j,i in enumerate(overlap):
            self.assertEqual(ins[i+1][0:2],(1,1))
            self.assertEqual(ins[i][4],(a if j==0 else b)["sram"])
            self.assertEqual(ins[i+1][2],(b if j==0 else a)["sram"])
        # A single tile does not emit meaningless overlap or allocate
        # a second slot. Non-greedy/invalid flag rejected.
        head.update(vocab=1,weights=pattern(8,7))
        one=compile_blocks(**spec)
        self.assertNotIn("final.weight_scratch_alt",one.manifest["tensors"])
        self.assertFalse(any(x[0]==3 and x[1]&64 for x in struct.iter_unpack("<BB7H",one.program)))
        head["greedy"]=False
        with self.assertRaises(ValueError):compile_blocks(**spec)
        head.update(greedy=True,prefetch=1)
        with self.assertRaises(ValueError):compile_blocks(**spec)
    def test_aligned_ddr_payloads(self):
        import struct
        from python.tests.generate_packed_fixture import pattern
        spec=make_spec(2,3,7,2,3)
        spec.update(reuse_workspace=True,compact_workspace=True,strided_heads=True,ucode_base=0xe000)
        spec["lm_head"]=dict(vocab=13,tile_rows=5,weights=pattern(39,7),
                             weight_scale=[7,10],gamma=[16]*3,beta=[0]*3,greedy=True,prefetch=True)
        old=compile_blocks(**spec)
        new=compile_blocks(**spec,align_ddr=True)
        self.assertGreater(new.manifest["alignment_padding_bytes"],0)
        self.assertEqual(len(new.ddr)-len(old.ddr),new.manifest["alignment_padding_bytes"])
        self.assertEqual(len(old.program),len(new.program))
        self.assertEqual(len(old.manifest["loads"]),len(new.manifest["loads"]))
        base=old.manifest["ddr_base"]
        # Every actual load payload is unchanged, with its DDR lane
        # matching SRAM. Tile padding is not in any requested interval.
        old_loads=old.manifest["loads"]
        new_loads=new.manifest["loads"]
        instructions=[x for x in struct.iter_unpack("<BB7H",new.program) if x[0]==1]
        for (before,n),(after,m),ins in zip(old_loads,new_loads,instructions,strict=True):
            self.assertEqual(n,m)
            self.assertEqual(after%8,ins[2]%8)
            self.assertEqual((ins[8]<<16)|ins[3],after)
            self.assertEqual(old.ddr[before-base:before-base+n],new.ddr[after-base:after-base+m])
        self.assertEqual(len(new.manifest["lm_head"]["weight_tile_ddr"]),3)
        with self.assertRaises(ValueError):compile_blocks(**spec,align_ddr=1)
        for width in (16,32):
            wide=compile_blocks(**spec,align_ddr=True,memory_word_bytes=width)
            self.assertEqual(wide.manifest["memory_word_bytes"],width)
            self.assertEqual(len(wide.ddr)-len(old.ddr),wide.manifest["alignment_padding_bytes"])
            self.assertEqual(len(wide.program),len(old.program))
            commands=[x for x in struct.iter_unpack("<BB7H",wide.program) if x[0]==1]
            for (before,n),(after,m),ins in zip(old_loads,wide.manifest["loads"],commands,strict=True):
                self.assertEqual(n,m)
                self.assertEqual(after%width,ins[2]%width)
                self.assertEqual((ins[8]<<16)|ins[3],after)
                self.assertEqual(old.ddr[before-base:before-base+n],wide.ddr[after-base:after-base+m])
        for invalid in (0,4,24,64,True,"32"):
            with self.assertRaises(ValueError):compile_blocks(**spec,memory_word_bytes=invalid)
    def test_trained_generation_validation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from types import SimpleNamespace
        from python.tools.rtl_tinystories_generate import run_verified_step
        report=dict(quantized_reference_argmax=257,fp64_argmax=257,
                    fp64_rank_of_quantized_token=1,logits_mae=.5)
        with TemporaryDirectory() as d:
            directory=Path(d)
            def result(token,returncode=0,audit=True):
                def run(args,cwd,check,stdout,stderr):
                    (directory/"actual_token.bin").write_bytes(token)
                    if audit:stdout.write("PASS: 8 independent DDR layer snapshots and guards\n")
                    stdout.write("PASS: program finished execution in 123 cycles\n")
                    return SimpleNamespace(returncode=returncode)
                return run
            with patch("python.tools.rtl_tinystories_generate.subprocess.run",side_effect=result(raw(257))):
                actual,diag=run_verified_step(Path("/sim"),directory,report)
                self.assertEqual(int.from_bytes(actual,"little"),257)
                self.assertEqual(diag["cycles"],123)
                self.assertTrue(diag["fp64_match"])
                with self.assertRaisesRegex(RuntimeError,"stale"):run_verified_step(Path("/sim"),directory,report)
            for r in (result(raw(258)),result(raw(257),1),result(raw(257),audit=False),result(b"")):
                (directory/"actual_token.bin").unlink()
                with patch("python.tools.rtl_tinystories_generate.subprocess.run",side_effect=r):
                    with self.assertRaises((RuntimeError,ValueError)):
                        run_verified_step(Path("/sim"),directory,report)
        seen=[]
        def execute(prefix,i):
            seen.append(prefix)
            return raw(i+10),{}
        result=greedy_loop([7454,2402],10,50257,50256,execute,context_limit=8,hardware=True)
        self.assertEqual(result["generated_tokens"],list(range(10,16)))
        self.assertEqual(result["stop_reason"],"context_limit")
        self.assertEqual(seen[-1],(7454,2402,10,11,12,13,14))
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
