"""Chained RTL cache regression with independent full-prefix golden checks."""
import argparse
import copy
from pathlib import Path
import subprocess
import tempfile

from python.tests.generate_packed_fixture import make_spec, pattern
from python.tools.kv_cache import fresh_cache, prepare_cached_fixture, read_verified_cache
from python.tools.compile_block import compile_blocks


def test(simulator):
    for hidden,heads,rf,start,vocab in ((8,2,4,3,37),(4,1,11,1,0),(64,16,4,8,257)):
        ffn=256 if hidden==64 else 12
        layers=8 if hidden==64 else 2
        full=make_spec(16,hidden,ffn,layers,heads)
        full.update(reuse_workspace=True,compact_workspace=True,strided_heads=True,
                    audit_layers=True,ucode_base=0xa000,residual_frac=rf)
        if hidden==64:full["align_ddr"]=True
        if rf!=4:
            for b in full["blocks"]:
                b["weight_scales"]={w:[1,8] for w in ("wq","wk","wv","wo","w1","w2")}
        if vocab:
            full["lm_head"]={"vocab":vocab,"tile_rows":97 if hidden==64 else 16,
                             "weights":pattern(vocab*hidden,9),"weight_scale":[7,10],
                             "gamma":[16]*hidden,"beta":[0]*hidden,"greedy":hidden==64}
        cache=fresh_cache(layers)
        with tempfile.TemporaryDirectory() as root:
            for n in range(start,17 if hidden==64 else start+3):
                spec=full|{"tokens":n,"input_codes":full["input_codes"][:n*hidden]}
                path=Path(root)/str(n)
                layout=prepare_cached_fixture(path,spec,cache)
                assert layout["tokens"]==(start if n==start else 1)
                assert layout["cache_tokens"]==n
                subprocess.run([simulator,str(path)],cwd=path,check=True)
                cache=read_verified_cache(path,layout)
            if hidden == 8:
                # Correct shape but wrong past data must fail the hardware
                # cache golden comparison; the reference never seeds it.
                corrupt=copy.deepcopy(cache)
                corrupt[0]["K"][0] ^= 1
                n=start+3
                badpath=Path(root)/"corrupt"
                prepare_cached_fixture(badpath,full|{"tokens":n,"input_codes":full["input_codes"][:n*hidden]},corrupt)
                bad=subprocess.run([simulator,str(badpath)],cwd=badpath,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                assert bad.returncode and not (badpath/"actual_cache.bin").exists()
            # Reject invalid lengths and shape, including mismatched layers.
            for bad in (cache[:-1], [{"K":[0],"V":[0]}]*layers,
                        [{"K":[0]*(16*hidden),"V":[0]*(16*hidden)}]*layers):
                try:
                    compile_blocks(**(full|{"tokens":1,"input_codes":full["input_codes"][:hidden],"kv_cache":bad}))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Accepted malformed or overflowing cache")
    print("PASS: chained RTL K/V, mixed precision, and 16-token context")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("simulator",type=Path)
    test(str(p.parse_args().simulator.resolve(strict=True)))
