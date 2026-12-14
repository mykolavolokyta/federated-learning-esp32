"""Audit a completed Flower experiment without accessing the board."""
import base64
import json
import re
import sys
import tomllib
import zlib
from pathlib import Path
import numpy as np
from fl_data import read, split
from fl_model_ref import Model, unpack, delta_norm

def verify(out):
    def rows(name):
        return [json.loads(line) for line in (out/name).read_text().splitlines()]
    cfg = json.loads((out/"config.json").read_text())
    m = cfg["rounds"]
    n = tomllib.loads((out/"pyproject.toml").read_text())["tool"]["flwr"]["federations"]["local"]["options"]["num-supernodes"]
    rounds = rows("rounds.jsonl")
    clients = rows("clients.jsonl")
    groups = [[c for c in clients if c["round"]==i] for i in range(1,m+1)]
    failed = []
    def check(ok,label):
        print("[OK]" if ok else "[FAIL]",label)
        if not ok:
            failed.append(label)
    check([r["round"] for r in rounds]==list(range(m+1)) and len(clients)==m*n,"Complete logs")
    check(n>=2 and all(sorted(c["client"] for c in g)==list(range(n)) for g in groups),
          f"F1  {n} distinct clients x {m} rounds")
    sizes = [len(split(i)[1]) for i in range(n)]
    check(len(set(sizes))>1 and all(len({c["acc"] for c in g})>1 for g in groups)
          and all(c["num-examples"]==sizes[c["client"]] for c in clients), f"F2  train sizes {sizes}, different accuracies")
    check(all(0<r["delta"]<max(c["delta"] for c in g) for r,g in zip(rounds[1:],groups)),
          f"F3  server update below client maximum in all {m} rounds")
    check(rounds[-1]["acc"]>rounds[0]["acc"] and rounds[-1]["acc"]>rounds[1]["acc"],
          f'F4  global accuracy {rounds[0]["acc"]:.2%} -> {rounds[-1]["acc"]:.2%}')
    blobs = [(out/f"global-{i}.bin").read_bytes() for i in range(m+1)]
    test = read("test")
    for i,b in enumerate(blobs):
        p = unpack(b)
        np.testing.assert_allclose(Model(p).evaluate(*test),[rounds[i]["loss"],rounds[i]["acc"]],atol=1e-6)
        if i:
            np.testing.assert_allclose(delta_norm(p,unpack(blobs[i-1])),rounds[i]["delta"],atol=1e-6)
    print(f"[OK] Retested {len(blobs)} saved models on {len(test[1])} test samples")
    hist = np.array([np.bincount(split(i)[1],minlength=10) for i in range(n)])
    tv = np.abs(hist/np.array(sizes)[:,None]-hist.sum(0)/hist.sum()).sum(1)/2
    print("Class skew, TV vs pooled train:",tv.round(4),"mean",round(tv.mean(),4))
    hw = [c for c in clients if c["serial"]]
    if cfg["hardware"]:
        before,after = rows("counters.jsonl")
        lines = [line.split(" ",1)[1] for line in (out/"usb.log").read_text().splitlines()]
        times = [int(v.split(" ms=")[1].split()[0]) for v in lines if v.startswith("< OK loss=") and " ms=" in v]
        events = [int(v.split(" fits=")[1]) for v in lines if " op=fit_end fits=" in v]
        check(len(hw)==m and all(c["client"]==0 and c["ms"]>0 for c in hw) and
              times==[c["ms"] for c in hw] and events==list(range(1,m+1)), f"F5  board FIT times (ms) {times}")
        allowed = (r"< (READY|OK restart|OK crc=[0-9a-f]{8}|OK chip=ESP32-S3 rev=\d+ idf=[\w.-]+ id=[\da-f]+ fw=[\d.]+ free=\d+ shape=64-16-10 params=1210 n=152 train=122 val=30 fits=\d+ setw=\d+ getw=\d+"
                   r"|OK loss=[\d.]+ acc=[\d.]+( ms=\d+ delta=[\d.]+)?|EV t=\d+ op=(setw|fit_begin epochs=\d+ lr=[\d.]+|fit_end fits=\d+))")
        safe = True
        downloads = 0
        for i,v in enumerate(lines):
            if v=="> GETW":
                part=lines[i+1:i+8]
                data=base64.b64decode("".join(s[4:] for s in part),validate=True)
                safe &= all(s.startswith("< W ") for s in part) and len(data)==4840
                safe &= lines[i+8]==f"< OK crc={zlib.crc32(data):08x}"
                safe &= abs(delta_norm(unpack(data),unpack(blobs[downloads]))-hw[downloads]["raw"])<1e-5
                downloads+=1
            elif v.startswith("> SETW "):
                k=sum(s=="> GETW" for s in lines[:i])
                data=base64.b64decode("".join(s[2:] for s in lines[i+2:i+9]),validate=True)
                safe &= data==blobs[k] and v==f"> SETW {zlib.crc32(data):08x}"
            elif v.startswith("< ") and not v.startswith("< W "):
                safe &= bool(re.fullmatch(allowed,v))
            elif not v.startswith(("> ","< W ")):
                safe=False
        check(safe and downloads==m and sum(s.startswith("< W ") for s in lines)==7*m
              and sum(s.startswith("> SETW ") for s in lines)==m,
              f"F6  only protocol responses, events and {downloads} CRC-checked weight uploads")
        check(before["id"]==after["id"]==cfg["device"] and all(int(before[k])==0 and int(after[k])==m
              for k in ("fits","setw","getw")),f"Counters FIT/SETW/GETW 0 -> {m}, {4840*m} weight bytes each way")
    else:
        check(not hw and all(r["tx"]==r["rx"]==0 for r in rounds),"Virtual only, F5/F6 not applicable")
    if failed:
        raise SystemExit("Audit failed")

if __name__=="__main__":
    verify(Path(sys.argv[1]))

