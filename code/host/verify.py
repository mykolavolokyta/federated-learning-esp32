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
    fault = cfg.get("fail-client",-1)
    expected = [sorted(set(range(n))-({fault} if r==cfg.get("fail-round") else set()))
                for r in range(1,m+1)]
    if fault>=0:
        failure, = rows("failures.jsonl")
        check(failure["missing"]==[fault] and failure["round"]==cfg["fail-round"]
              and bool(failure["errors"]) and cfg["fail-round"]<m,
              f"Controlled loss of client {fault} in round {cfg['fail-round']}")
    check([r["round"] for r in rounds]==list(range(m+1)) and len(clients)==sum(map(len,expected)),"Complete logs")
    check(all(len(g)>=2 and sorted(c["client"] for c in g)==ids for g,ids in zip(groups,expected)),
          f"F1  participants per round {[len(g) for g in groups]}")
    check(all(r["model_bytes"]==9680*len(g) and r["tx"]==sum(c["tx"] for c in g)
              and r["rx"]==sum(c["rx"] for c in g) for r,g in zip(rounds[1:],groups)),
          f"Weight bytes {sum(r['model_bytes'] for r in rounds)}, USB tx/rx {sum(r['tx'] for r in rounds)}/{sum(r['rx'] for r in rounds)}")
    sizes = [len(split(i)[1]) for i in range(n)]
    counts = [len({c["acc"] for c in g}) for g in groups]
    check(all(len({c["num-examples"] for c in g})>1 for g in groups) and min(counts)>1
          and all(c["num-examples"]==sizes[c["client"]] for c in clients), f"F2  train sizes {sizes}, distinct accuracies {counts}")
    gaps = [round(max(c["delta"] for c in g)-r["delta"],6) for r,g in zip(rounds[1:],groups)]
    check(all(0<r["delta"]<max(c["delta"] for c in g) for r,g in zip(rounds[1:],groups)),
          f"F3  max client norm minus server norm {gaps}")
    check(rounds[-1]["acc"]>rounds[0]["acc"] and rounds[-1]["acc"]>rounds[1]["acc"],
          f'F4  global accuracy {rounds[0]["acc"]:.2%} -> {rounds[1]["acc"]:.2%} -> {rounds[-1]["acc"]:.2%}')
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
        modern = before["fw"]=="0.4"
        if modern:
            ops = [dict(f.split("=",1) for f in v.split()[2:]) for v in lines if v.startswith("< EV ")]
            stamps = [int(e["t"]) for e in ops]
            check([e["op"] for e in ops]==["setw","fit_begin","fit_end","getw","eval"]*m
                  and stamps==sorted(stamps),f"Board events {len(ops)}/{5*m} in order")
            durations = [int(e["eval_us"]) for e in ops if e["op"]=="eval"]
            check(durations==[c["eval-us"] for c in hw] and min(durations)>0,
                  f"Validation times (us) {durations}")
            check(all(int(before[k])==0 and int(after[k])==m*4840 for k in ("rx_weights","tx_weights")),
                  f"Board weight bytes RX={after['rx_weights']} TX={after['tx_weights']}")
            starts = [i for i,s in enumerate(lines) if s=="> INFO"][2:2+m]
            for i,start in enumerate(starts):
                end = lines.index("> EVAL",start)+3
                block = lines[start:end]
                tx = sum(len(s[2:])+1 for s in block if s.startswith("> "))
                rx = sum(len(s[2:])+2 for s in block if s.startswith("< "))
                check((tx,rx)==(hw[i]["tx"],hw[i]["rx"]),f"Round {i+1} USB bytes {tx}/{rx}")
        times = [int(v.split(" ms=")[1].split()[0]) for v in lines if v.startswith("< OK loss=") and " ms=" in v]
        finished = [dict(field.split("=",1) for field in v.split()[2:])
                    for v in lines if " op=fit_end " in v]
        events = [int(event["fits"]) for event in finished]
        if modern:
            check(times==[int(e["ms"]) for e in finished],"FIT response matches device event times")
        check(len(hw)==m and all(c["client"]==0 and c["ms"]>0 for c in hw) and
              times==[c["ms"] for c in hw] and events==list(range(1,m+1)), f"F5  board FIT times (ms) {times}")
        allowed = (r"< (READY|OK restart|OK crc=[0-9a-f]{8}|OK chip=ESP32-S3 rev=\d+ idf=[\w.-]+ id=[\da-f]+ fw=[\d.]+ free=\d+ shape=64-16-10 params=1210 n=152 train=122 val=30 fits=\d+ setw=\d+ getw=\d+"
                   r"|OK loss=[\d.]+ acc=[\d.]+( ms=\d+ delta=[\d.]+)?|EV t=\d+ op=(setw|fit_begin epochs=\d+ lr=[\d.]+|fit_end fits=\d+))")
        if modern:
            allowed = allowed.replace(r"getw=\d+",r"getw=\d+ rx_weights=\d+ tx_weights=\d+")
            allowed = allowed.replace(r"delta=[\d.]+)?",r"delta=[\d.]+| eval_us=\d+)")
            allowed = allowed.replace("op=(setw|",r"op=((?:setw|getw) bytes=4840 crc=[0-9a-f]{8}|eval n=30 eval_us=\d+ acc=[\d.]+|")
            allowed = allowed.replace("fit_end fits=",r"fit_end ms=\d+ fits=")
        safe = True
        downloads = 0
        for i,v in enumerate(lines):
            if v=="> GETW":
                part=lines[i+1:i+8]
                data=base64.b64decode("".join(s[4:] for s in part),validate=True)
                safe &= all(s.startswith("< W ") for s in part) and len(data)==4840
                crc=f"{zlib.crc32(data):08x}"
                safe &= lines[i+8+int(modern)]==f"< OK crc={crc}"
                if modern:
                    safe &= lines[i+8].endswith(f"op=getw bytes=4840 crc={crc}")
                safe &= abs(delta_norm(unpack(data),unpack(blobs[downloads]))-hw[downloads]["raw"])<1e-5
                downloads+=1
            elif v.startswith("> SETW "):
                k=sum(s=="> GETW" for s in lines[:i])
                data=base64.b64decode("".join(s[2:] for s in lines[i+2:i+9]),validate=True)
                safe &= data==blobs[k] and v==f"> SETW {zlib.crc32(data):08x}"
                safe &= lines[i+1]=="< READY" and lines[i+10]==f"< OK crc={zlib.crc32(data):08x}"
                if modern:
                    safe &= lines[i+9].endswith(f"op=setw bytes=4840 crc={zlib.crc32(data):08x}")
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

