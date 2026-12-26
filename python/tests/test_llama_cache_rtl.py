"""Numerical Llama compiler regression; only verified RTL cache is reused."""
import argparse
import copy
from pathlib import Path
import subprocess
import tempfile

from python.tests.generate_packed_fixture import make_spec, pattern, generate
from python.tools.kv_cache import fresh_cache, prepare_cached_fixture, read_verified_cache
from python.tools.compile_block import compile_blocks


def llama_spec(tokens, hidden, ffn, layers, heads, kv_heads):
    spec=make_spec(tokens,hidden,ffn,layers,heads)
    spec.update(architecture="llama",kv_heads=kv_heads)
    kv_width=hidden//heads*kv_heads
    for i,b in enumerate(spec["blocks"]):
        b["wk"]=pattern(hidden*kv_width,2+i*7)
        b["wv"]=pattern(hidden*kv_width,3+i*7)
        b["w_up"]=pattern(hidden*ffn,13+i*7)
        b.pop("b1",None); b.pop("b2",None)
        # Include Qwen-style optional projection bias for grouped heads.
        b["bk"]=pattern(kv_width,i+14); b["bv"]=pattern(kv_width,i+15)
        b["b_up"]=pattern(ffn,i+16)
        b["weight_scales"]={"w_up":[3,6],"wk":[3,6]}
    return spec


def test(simulator):
    with tempfile.TemporaryDirectory() as root:
        root=Path(root)
        # Non-reused packed SRAM verifies every tensor, including RoPE
        # coefficient loads and both projected and rotated Q/K.
        plain=llama_spec(3,8,12,2,2,1)
        plain["ucode_base"]=0xe000
        path=root/"all_tensors"
        generate(path,plain)
        subprocess.run([simulator,str(path)],cwd=path,check=True)
        # Check all retained tensors and actual cache chaining, for GQA and
        # the exact TinyLLama hidden/head/layer/FFN dimensions.
        for hidden,ffn,layers,heads,kv_heads,start in ((8,12,2,2,1,3),(64,256,8,16,16,1)):
            full=llama_spec(start+2,hidden,ffn,layers,heads,kv_heads)
            full.update(reuse_workspace=True,compact_workspace=True,strided_heads=True,
                        stream_projections=True,audit_layers=True,align_ddr=True,ucode_base=0xa000)
            full["lm_head"]={"vocab":37,"tile_rows":16,"weights":pattern(37*hidden,9),
                            "weight_scale":[7,10],"gamma":[16]*hidden,"greedy":False}
            cache=fresh_cache(layers)
            for n in range(start,start+3):
                spec=full|{"tokens":n,"input_codes":full["input_codes"][:n*hidden]}
                path=root/f"{hidden}_{n}"
                layout=prepare_cached_fixture(path,spec,cache)
                assert layout["cache_width"]==hidden//heads*kv_heads
                assert layout["cache_tokens"]==n
                subprocess.run([simulator,str(path)],cwd=path,check=True)
                cache=read_verified_cache(path,layout)
            if hidden==8:
                corrupt=copy.deepcopy(cache)
                corrupt[0]["K"][0]^=1
                spec=llama_spec(start+3,hidden,ffn,layers,heads,kv_heads)
                spec.update(reuse_workspace=True,compact_workspace=True,strided_heads=True,
                            audit_layers=True,ucode_base=0xa000)
                # Ensure the independent reference cannot silently accept
                # corrupted prior rotated K bytes.
                path=root/"corrupt"
                prepare_cached_fixture(path,spec,corrupt)
                bad=subprocess.run([simulator,str(path)],cwd=path,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                assert bad.returncode and not (path/"actual_cache.bin").exists()
        # Reject invalid grouped head count and unsupported mixed precision.
        for change in ({"kv_heads":3},{"residual_frac":11},{"rope_theta":0}):
            try: compile_blocks(**(plain|change))
            except ValueError: pass
            else: raise AssertionError(f"accepted {change}")
    print("PASS: Llama packed GQA, absolute RoPE and chained rotated cache")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("simulator",type=Path)
    test(str(parser.parse_args().simulator.resolve(strict=True)))
