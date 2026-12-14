"""Lab 3. Run only after loading the indicated shard on the board."""
import sys, os, time, subprocess as sp, json, hashlib, zlib, base64, contextlib
from pathlib import Path
from baselines import BASE, read, train_part, metrics, Model, pack
from board import Board
from fl_model_ref import init_weights
sys.path.insert(0, str(BASE.parent/"lab2"))
import start

PORT = os.getenv("LAB_COM","COM5")
RESULTS = BASE/"results"

def dump(path, data):
    path.write_text(json.dumps(data,indent=2),encoding="utf8")

def set_weights(b, blob):
    crc = f"{zlib.crc32(blob):08x}"
    assert len(blob)==4840
    ack = b.request("SETW "+crc,base64.b64encode(blob).decode())
    if ack["crc"]!=crc: raise ValueError("CRC")
    return crc

def run(k,local=False):
    data = BASE/"data"/min(k,"K4")
    r,e = (10,3) if local else {"K5":(30,1),"K6":(3,10)}.get(k,(10,3))
    out = RESULTS/k/("L0" if local else "F")
    out.mkdir(parents=True,exist_ok=False)
    n = len(read(data/"data_0.bin")[1])
    test = read(data/"test.bin")
    params = init_weights(1)
    with contextlib.closing(Board(PORT,out/"usb.log")) as b:
        info=b.request("INFO")
        if info["fw"]!="0.5" or int(info["n"])!=n or int(info["train"])!=n-n//5:
            raise RuntimeError(info)
        print(k,out.name,info,flush=True)
        cfg=dict(config=k,mode=out.name,backend="serial",port=PORT,seed=1,lr=0.3,batch=16,
                 rounds=r,epochs_per_step=e,initial_crc=f"{zlib.crc32(pack(params)):08x}",
                 test_sha256=hashlib.sha256((data/"test.bin").read_bytes()).hexdigest(),
                 shard_sha256=hashlib.sha256((data/"data_0.bin").read_bytes()).hexdigest(),
                 counts=[len(train_part(data/f"data_{i}.bin")[1]) for i in range(4)],before=info)
        dump(out/"run.json",cfg)
        if local:
            with (out/"metrics.jsonl").open("w") as f:
                for i in range(r+1):
                    ms=0
                    if i:
                        params,rec=b.round(params,e)
                        ms=int(rec["fit"]["ms"])
                    row=dict(epoch=i*e,ms=ms,**metrics(Model(params),test))
                    print(json.dumps(row),file=f,flush=True)
            (out/"final.bin").write_bytes(pack(params))
    if not local:
        os.environ.update(LAB_RESULTS=str(out.parent),LAB_DATA=str(data))
        with contextlib.ExitStack() as stack:
            tasks=[]
            try:
                for role in ["link","0","1","2","3","run"]:
                    args=start.command(role,"B","F")
                    if role=="run":args[-1]+=f" num-server-rounds={r} local-epochs={e}"
                    print(k,args,flush=True)
                    log=stack.enter_context((out/(role+".log")).open("wb"))
                    proc=sp.Popen(args,cwd=start.BASE/"app",stdout=log,stderr=sp.STDOUT,
                                  creationflags=sp.CREATE_NO_WINDOW)
                    tasks.append(proc)
                    if role=="run":
                        if proc.wait(timeout=720):raise RuntimeError("Flower failed")
                    else:
                        time.sleep(2 if role=="link" else .4)
                        if any(p.poll() is not None for p in tasks): raise RuntimeError(role)
            finally:
                for p in reversed(tasks):
                    if p.poll() is None:
                        sp.run(["taskkill","/PID",str(p.pid),"/T","/F"],capture_output=True)
        rows=[json.loads(l) for l in (out/"rounds.jsonl").read_text().splitlines()]
        assert len(rows)==r+1 and all(x["sent"]==x["received"]==4 for x in rows[1:])
        row=rows[-1]
    with contextlib.closing(Board(PORT,out/"usb.log")) as b:
        cfg["after"]=b.request("INFO")
        dump(out/"run.json",cfg)
        for key in ["fits","setw","getw"]:
            assert int(cfg["after"][key])-int(info[key])==r
    print(k,out.name,row["acc"],flush=True)

def deploy(demo=False):
    path=RESULTS/"K3"
    dest=path/"demo" if demo else path
    dest.mkdir(exist_ok=True)
    with contextlib.closing(Board(PORT,dest/"eval.log")) as b:
        info=b.request("INFO")
        if info["n"]!="152": raise RuntimeError("Load the K3 samples first")
        print("K3", PORT, info["chip"], "n =", info["n"],"val =",info["val"])
        result={}
        for name in ["C","L0","F"]:
            blob=(path/name/("global-10.bin" if name=="F" else "final.bin")).read_bytes()
            result[name]=dict(crc=set_weights(b,blob),eval=b.request("EVAL"))
            print(name,result[name],flush=True)
        dump(dest/"eval.json",result)

if __name__=="__main__":
    k=sys.argv[1]
    if k not in [f"K{i}" for i in range(1,7)]:raise ValueError(k)
    if sys.argv[2:]==["--replay"]:
        RESULTS = RESULTS/"replay"
        run(k)
        for f in (RESULTS/k/"F").glob("global-*.bin"):
            if f.read_bytes()!=(RESULTS.parent/k/"F"/f.name).read_bytes():
                raise RuntimeError(f"Different weights in {f}")
    elif sys.argv[2:]==["--eval"] and k=="K3":
        deploy(demo=True)
    else:
        if k<="K4":run(k,True)
        run(k)
        if k=="K3":deploy()
