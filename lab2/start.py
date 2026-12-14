"""Local Flower deployment. Use one role per terminal or 'auto'."""
import os,sys,subprocess as sp,time,json,re
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
OUT=BASE/"results"
HOST=ROOT/"code/host"
DATA=ROOT/"code/data"
BIN=Path(sys.executable).parent
sys.path.insert(0,str(HOST))
os.environ.update(PYTHONUTF8="1",PYTHONPATH=str(HOST)+os.pathsep+str(BASE/"app"),
                  LAB_RESULTS=str(OUT),LAB_DATA=str(DATA),FLWR_TELEMETRY_ENABLED="0",
                  FLWR_HOME=str(BASE/".state"),OPENBLAS_NUM_THREADS="1")
os.environ["PATH"]=str(BIN)+os.pathsep+os.environ["PATH"]

def command(role,mode,name):
    loop="127.0.0.1:"
    if role=="link":
        return ["flower-superlink","--insecure","--fleet-api-address",loop+"9092",
                "--control-api-address",loop+"8000","--serverappio-api-address",loop+"9091"]
    if role=="run":
        cfg=f'output="{name}" min-nodes={1 if mode=="A" else 4} pause-after={3 if mode=="D" else 0}'
        return ["flwr","run",".","lab2","--stream","--run-config",cfg]
    i=int(role)
    node=f'partition-id={i} '
    if i==0 and mode!="C":
        node+='backend="serial" device-port="'+os.getenv("LAB_COM","COM5")+'"'
    else:
        node+=f'backend="sim" data-path="data_{i}.bin"'
    return ["flower-supernode","--insecure","--superlink",loop+"9092",
            "--clientappio-api-address",loop+str(9094+i),"--node-config",node]

def finish(mode,out):
    from fl_model_ref import unpack,pack
    from board import Board
    import base64,zlib
    blob=(out/"global-10.bin").read_bytes()
    assert len(blob)==4840 and pack(unpack(blob))==blob
    if mode in ("A","B"):
        b=Board(os.getenv("LAB_COM","COM5"),out/"usb.log")
        try:
            crc=f"{zlib.crc32(blob):08x}"
            if b.request("SETW "+crc,base64.b64encode(blob).decode())["crc"]!=crc:
                raise RuntimeError("Final model CRC")
            result=dict(crc=crc,eval=b.request("EVAL"),info=b.request("INFO"))
            (out/"final.json").write_text(json.dumps(result,indent=2))
            print(result,flush=True)
        finally:b.close()

def launch(role,mode,name):
    out=OUT/name
    if role=="continue":
        if mode!="D" or not (out/"global-3.bin").exists():raise RuntimeError("Wait for round 3")
        (out/"continue").touch()
        return
    if role in ("auto","run"):
        out.mkdir(exist_ok=False,parents=True)
    if role!="auto":
        args=command(role,mode,name)
        if role=="run" and mode=="D":
            with sp.Popen(args,cwd=BASE/"app") as proc:
                while proc.poll() is None and not (out/"global-3.bin").exists():
                    time.sleep(.25)
                if proc.poll() is None:
                    input("Round 3 finished. Unplug ESP32 and press Enter within 180 s. ")
                    (out/"continue").touch()
                if proc.wait():raise RuntimeError("Run failed")
        else:
            sp.run(args,cwd=BASE/"app",check=True)
        if role=="run":finish(mode,out)
        return
    tasks=[]
    try:
        for item in ["link","0"]+([] if mode=="A" else ["1","2","3"])+["run"]:
            args=command(item,mode,name)
            print(item,args,flush=True)
            with (out/f"{item}.log").open("wb") as f:
                proc=sp.Popen(args,cwd=BASE/"app",stdout=f,stderr=sp.STDOUT,
                              creationflags=getattr(sp,"CREATE_NO_WINDOW",0))
            tasks.append(proc)
            if item=="run":
                if proc.wait(timeout=480):raise RuntimeError("Run failed")
            else:
                time.sleep(2 if item=="link" else .35)
                if any(p.poll()!=None for p in tasks):raise RuntimeError("Role failed")
        finish(mode,out)
    finally:
        for p in reversed(tasks):
            if p.poll() is None:
                if os.name=="nt":sp.run(["taskkill","/PID",str(p.pid),"/T","/F"],stdout=sp.DEVNULL)
                else:p.terminate()

if __name__=="__main__":
    role,mode,name=sys.argv[1:]
    if mode not in list("ABCD") or not re.fullmatch("[a-zA-Z0-9_-]+",name):raise ValueError(name)
    launch(role,mode,name)
