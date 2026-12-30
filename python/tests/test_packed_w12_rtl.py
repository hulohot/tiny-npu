"""Lossless W12 transport: packed DDR bytes vs identical signed INT8 planes."""
import argparse,json,re,tempfile
from pathlib import Path
import numpy as np
from python.tests.test_precision_vocabulary_rtl import run
from python.tools.compile_precision_projection import compile_precision_projection

def test(sim,word):
    rng=np.random.default_rng(12)
    with tempfile.TemporaryDirectory() as root:
        p=Path(root)
        for k,n,tile,greedy,scale in ((896,1024,16,True,None),(4864,7,3,False,None),(4864,7,3,False,[3,26]),(897,7,3,False,None)):
            x=rng.integers(-32768,32640,size=k,dtype=np.int64)
            w=rng.integers(-2048,2048,size=(n,k),dtype=np.int64)
            w[0,:8]=[-2048,-2047,-1921,-1920,1919,1920,2046,2047]
            reports={};payloads=[]
            for packed in (False,True):
                path=p/f"{k}-{n}-{scale}-{packed}"
                record,_=run(path,sim,x,w,131065,tile,word,greedy,ucode_base=0xb000,packed_w12=packed,weight_scale=scale)
                payloads.append(record[2]);log=(path/"rtl.log").read_text()
                traffic=re.search(r"PROFILE AXI read_bytes=(\d+) write_bytes=(\d+)",log)
                reports[str(packed)]={"cycles":int(re.search(r"program finished execution in (\d+) cycles",log)[1]),"read_bytes":int(traffic[1]),"write_bytes":int(traffic[2])}
            assert payloads[0]==payloads[1]
            expected=sum((min(tile,n-i)*k)//2 for i in range(0,n,tile))
            assert reports["False"]["read_bytes"]-reports["True"]["read_bytes"]==expected
            assert reports["False"]["write_bytes"]==reports["True"]["write_bytes"]
            print("PACKED_W12",json.dumps(dict(k=k,n=n,tile=tile,word_bytes=word,weight_scale=scale,comparison=reports)),flush=True)
    for bad in [-2049,2048]:
        try:compile_precision_projection([1],[bad],1,packed_w12=True)
        except ValueError:pass
        else:raise AssertionError("out-of-range W12 accepted")
    print("PASS: packed W12 exactly matches ordinary precision output, DDR payload and guards")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("simulator",type=Path);p.add_argument("--memory-word-bytes",type=int,default=32)
    a=p.parse_args();test(str(a.simulator.resolve(strict=True)),a.memory_word_bytes)
