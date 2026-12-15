"""Validate saved runs and calculate P1-P5 from weights and logs, offline."""
from baselines import BASE, Model, metrics, read, train_part
from fl_model_ref import unpack
import csv, hashlib, json, re, zlib, base64
import numpy as np

R=BASE/"results"
def obj(path):
    return json.loads(path.read_text(encoding="utf8"))

def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]

def check(blob,test,row):
    assert len(blob)==4840
    actual=metrics(Model(unpack(blob)),test)
    for key in ("classes","acc","loss"):
        np.testing.assert_allclose(row[key],actual[key],atol=1e-6)

def device(path,rounds,epochs,sha,counts,test,fed):
    cfg=obj(path/"run.json")
    assert (cfg["rounds"],cfg["epochs_per_step"])==(rounds,epochs)
    assert cfg["backend"]=="serial" and cfg["counts"]==counts
    assert cfg["initial_crc"]=="f8692cac" and cfg["test_sha256"]==sha
    for field,unit in (("fits",1),("setw",1),("getw",1),("rx_weights",4840),("tx_weights",4840)):
        assert int(cfg["after"][field])-int(cfg["before"][field])==rounds*unit
    log=(path/"usb.log").read_text()
    assert re.findall(r"op=fit_begin epochs=(\d+) lr=0.30000",log)==[str(epochs)]*rounds
    ms=list(map(int,re.findall(r"op=fit_end ms=(\d+)",log)))
    assert len(ms)==rounds
    sent=re.findall(r"op=setw bytes=4840 crc=(\w+)",log)
    got=re.findall(r"op=getw bytes=4840 crc=(\w+)",log)
    assert len(sent)==len(got)==rounds and sent[0]=="f8692cac"
    chunks=re.findall(r"< W (\S+)",log)
    assert len(chunks)==7*rounds
    for i in range(rounds):
        blob=base64.b64decode("".join(chunks[7*i:7*i+7]),validate=True)
        assert f"{zlib.crc32(blob):08x}"==got[i]
        if fed:
            prev=(path/f"global-{i}.bin").read_bytes()
            assert sent[i]==f"{zlib.crc32(prev):08x}"
        else:
            if i: assert got[i-1]==sent[i]
            check(blob,test,rows(path/"metrics.jsonl")[i+1])
    return (sum(ms)/len(ms),max(ms),sum(ms))

def audit(k):
    split=min(k,"K4")
    d=BASE/"data"/split
    test=read(d/"test.bin")
    sha=hashlib.sha256((d/"test.bin").read_bytes()).hexdigest()
    assert sha==hashlib.sha256((BASE.parent/"code/data/test.bin").read_bytes()).hexdigest()
    counts=[len(train_part(d/f"data_{i}.bin")[1]) for i in range(4)]
    cbytes=[(d/f"data_{i}.bin").stat().st_size+4840 for i in range(4)]
    final={}
    for name in ("C","L0","L1","L2","L3"):
        p=R/split/name
        seq=rows(p/"metrics.jsonl")
        assert [r["epoch"] for r in seq]==list(range(0,31,1 if name=="C" else 3))
        check((p/"final.bin").read_bytes(),test,seq[-1])
        final[name]=seq[-1]
        if name=="C":central=seq
        if name=="L0":
            local_ms=device(p,10,3,sha,counts,test,False)
        else:
            cfg=obj(p/"config.json")
            assert cfg["counts"]==counts and cfg["train"]==(sum(counts) if name=="C" else counts[int(name[1])])
            assert cfg["test_sha256"]==sha and cfg["initial_crc"]=="f8692cac"
    p=R/k/"F"
    r,e={"K5":(30,1),"K6":(3,10)}.get(k,(10,3))
    seq=rows(p/"rounds.jsonl")
    clients=rows(p/"clients.jsonl")
    assert len(seq)==r+1 and len(clients)==4*r
    assert not (p/"failures.jsonl").exists()
    assert (p/"server.log").read_text().count("received 4 results and 0 failures")==r
    for i,row in enumerate(seq):
        assert row["round"]==i
        check((p/f"global-{i}.bin").read_bytes(),test,row)
        if not i: continue
        group=[v for v in clients if v["round"]==i]
        assert [v["client"] for v in group]==[0,1,2,3]
        assert [v["num-examples"] for v in group]==counts
        assert group[0]["tx"]>0 and group[0]["rx"]>0
        assert row["sent"]==row["received"]==4 and row["model_bytes"]==8*4840
    fed_ms=device(p,r,e,sha,counts,test,True)
    final["F"]=seq[-1]
    target=.95*final["C"]["acc"]
    def first(s,key):
        return next((row[key] for row in s if row["acc"]>=target),None)
    if k=="K3":
        for name,v in obj(R/k/"eval.json").items():
            blob=(R/k/name/("global-10.bin" if name=="F" else "final.bin")).read_bytes()
            assert f"{zlib.crc32(blob):08x}"==v["crc"]
    return dict(k=k,split=split,rounds=r,epochs=e,final=final,local_ms=local_ms,fed_ms=fed_ms,
                c_bytes=cbytes,f_bytes=2*4840*r,threshold=target,
                c_epoch=first(central,"epoch"),f_round=first(seq,"round"),
                gap_pp=100*(final["C"]["acc"]-final["F"]["acc"]),
                gain_pp=[100*(final["F"]["acc"]-final[f"L{i}"]["acc"]) for i in range(4)])

if __name__=="__main__":
    all_runs=[audit(f"K{i}") for i in range(1,7)]
    (R/"summary.json").write_text(json.dumps(all_runs,indent=2))
    with (R/"comparison.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["K","approach","acc","worst_acc","worst_digits","gain_pp_F_minus_L","gap_pp_C_minus_F",
                    "target","first_step","bytes_node0","bytes_node1","bytes_node2","bytes_node3","mean_ms","max_ms","sum_ms"])
        for a in all_runs:
            print(a["k"],a["final"]["F"]["acc"],a["gain_pp"],a["gap_pp"])
            for name,v in a["final"].items():
                worst=min(v["classes"])
                digits=" ".join(str(i) for i,c in enumerate(v["classes"]) if c==worst)
                gain=a["gain_pp"][int(name[1])] if name.startswith("L") else ""
                traffic=a["c_bytes"] if name=="C" else [a["f_bytes"] if name=="F" else 0]*4
                timing=a["fed_ms"] if name=="F" else a["local_ms"] if name=="L0" else (0,0,0)
                w.writerow([a["k"],name,v["acc"],worst,digits,gain,a["gap_pp"] if name=="F" else "",
                            a["threshold"],{"C":a["c_epoch"],"F":a["f_round"]}.get(name),*traffic,*timing])
