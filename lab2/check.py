"""Replay saved server evaluations and verify the supplied shards."""
import json,re,sys,zlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"code/host"))
from fl_data import DATA, read, split
from fl_model_ref import Model,unpack,pack,init_weights

def preflight():
    expected=[[10,68,0,3,5,0,1,21,0,44],[23,7,70,75,10,95,46,55,67,0],
              [91,62,71,1,10,40,96,48,0,33],[18,9,1,67,120,11,2,19,72,67]]
    for i,n in enumerate([9900,29140,29400,25110,23355]):
        name=f"data_{i}" if i<4 else "test"
        y=read(name)[1]
        count=np.bincount(y,minlength=10).tolist()
        assert (DATA/(name+".bin")).stat().st_size==n
        if i<4:assert count==expected[i]
        print(name,n,len(y),count)
    s=(BASE/"app/server_app.py").read_text()
    matches=re.findall(r"\b(?:serial|port|backend)\b",s,re.I)
    assert not matches
    print("ServerApp search (serial|port|backend), whole words:",matches)
    assert zlib.crc32(pack(init_weights(1)))==0xf8692cac

def audit(mode,name):
    path=BASE/"results"/name
    def rows(file):
        return [json.loads(s) for s in (path/file).read_text().splitlines()]
    rounds=rows("rounds.jsonl")
    clients=rows("clients.jsonl")
    test,y=read("test")
    assert len(rounds)==11
    for i,r in enumerate(rounds):
        assert r["round"]==i
        model=Model(unpack((path/f"global-{i}.bin").read_bytes()))
        pred=model._logits(test)[0].argmax(1)
        np.testing.assert_allclose(r["acc"],np.mean(pred==y))
        np.testing.assert_allclose(r["classes"],[np.mean(pred[y==k]==k) for k in range(10)])
        if not i:continue
        g=[v for v in clients if v["round"]==i]
        ids=[0] if mode=="A" else ([1,2,3] if mode=="D" and i>3 else [0,1,2,3])
        assert [v["client"] for v in g]==ids and len({v["node"] for v in g})==len(ids)
        assert r["received"]==len(g) and r["sent"]==(1 if mode=="A" else 4)
        for v in g:
            assert v["num-examples"]==len(split(v["client"])[1])
            assert (v["tx"]>0)==(v["client"]==0 and mode!="C")
        assert r["model_bytes"]==(r["sent"]+r["received"])*4840
    if mode=="D":
        fails=rows("failures.jsonl")
        assert [f["round"] for f in fails]==list(range(4,11))
    if mode in ("A","B"):
        final=json.loads((path/"final.json").read_text())
        assert final["crc"]==f'{zlib.crc32((path/"global-10.bin").read_bytes()):08x}'
        print("Local EVAL",final["eval"])
    print(name,"global",r["acc"],"2/5/8",[r["classes"][k] for k in (2,5,8)])
    print("Model bytes, training rounds",sum(r["model_bytes"] for r in rounds))
    print("USB bytes, training rounds",sum(v["tx"]+v["rx"] for v in clients))
    print("Node 0 mean ms",np.mean([v["ms"] for v in clients if v["client"]==0]))
if __name__=="__main__":
    preflight()
    for name in sys.argv[1:]:
        audit(name[0],name)
