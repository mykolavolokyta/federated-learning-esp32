import json
import time
import shutil
from pathlib import Path
import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord, Message, RecordDict, Error
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg
from fl_model_ref import Model, init_weights, delta_norm, pack
from fl_data import read, split
from board import Board

client = ClientApp()
server = ServerApp()
ROOT = Path(__file__).resolve().parent

def folder(cfg):
    return ROOT.parents[1] / "results" / cfg["output"]

def append(path, row):
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(row, allow_nan=False),file=f)

def info(cfg, reset=False):
    def connect():
        return Board(cfg["port"], folder(cfg)/"usb.log")
    b = connect()
    try:
        def check():
            d = b.request("INFO")
            if d["id"] != cfg["device"] or d["train"] != "122":
                raise RuntimeError(d)
            return d
        check()
        if reset:
            b.request("restart")
            b.close()
            time.sleep(3)
            b = connect()
        d = check()
        if reset and any(int(d[k]) for k in ("fits","setw","getw")):
            raise RuntimeError(d)
        return d
    finally:
        b.close()

@client.train()
def train(msg, context):
    cfg = msg.content["config"]
    i = int(context.node_config["partition-id"])
    p = msg.content["arrays"].to_numpy_ndarrays()
    hw = i == 0 and cfg["hardware"]
    if not hw and i == cfg["fail-client"] and cfg["server-round"] == cfg["fail-round"]:
        return Message(error=Error(code=1,reason="Controlled client failure"),reply_to=msg)
    tx = rx = 0
    if hw:
        b = Board(cfg["port"], folder(cfg)/"usb.log")
        try:
            new, d = b.round(p, cfg["epochs"], cfg["lr"])
        finally:
            b.close()
        fit, val = d["fit"], d["val"]
        n, ms, tx, rx = d["train"], int(fit["ms"]), d["tx"], d["rx"]
    else:
        x,y,v,w = split(i)
        n = len(y)
        model = Model(p)
        start = time.perf_counter()
        fit = model.fit(x,y,cfg["epochs"],cfg["lr"],16,1)
        ms = (time.perf_counter()-start)*1000
        loss,acc = model.evaluate(v,w)
        val = dict(loss=loss,acc=acc)
        new = model.get()
    raw = float(delta_norm(new,p))
    if raw > cfg["clip"] > 0:
        new = [a+(b-a)*(cfg["clip"]/raw) for a,b in zip(p,new)]
    metrics = MetricRecord({"num-examples":n, "client":i, "serial":int(hw),
        "loss":float(fit["loss"]), "acc":float(fit["acc"]), "ms":float(ms),
        "val-loss":float(val["loss"]), "val-acc":float(val["acc"]),
        "delta":float(delta_norm(new,p)), "raw":raw,"tx":tx,"rx":rx,
        "eval-us":int(val.get("eval_us",0))})
    return Message(content=RecordDict({"arrays":ArrayRecord(new),"metrics":metrics}),reply_to=msg)

class LoggedAvg(FedAvg):
    def configure_train(self,server_round,arrays,config,grid):
        self.start_time = time.perf_counter()
        self.old = arrays.to_numpy_ndarrays()
        return super().configure_train(server_round,arrays,config,grid)

    def aggregate_train(self,server_round,replies):
        replies = list(replies)
        errors = [m for m in replies if m.has_error()]
        timeouts = self.count-len(replies)
        replies = [m for m in replies if not m.has_error()]
        replies.sort(key=lambda m:m.content["metrics"]["client"])
        self.rows = [dict(m.content["metrics"]) for m in replies]
        ids = {r["client"] for r in self.rows}
        expected = set(range(self.count))
        if len(ids)!=len(self.rows) or not ids<=expected or timeouts<0:
            raise RuntimeError("Invalid client set")
        if ids != expected:
            append(self.out/"failures.jsonl",dict(round=server_round,missing=sorted(expected-ids),
                   timeouts=timeouts,errors=[str(m.error) for m in errors]))
        if self.hardware and not any(r["client"]==0 and r["serial"] for r in self.rows):
            raise RuntimeError("ESP32 unavailable; refusing to substitute a virtual client")
        if len(ids)<2:
            raise RuntimeError("Insufficient participants for FedAvg")
        for row in self.rows:
            append(self.out/"clients.jsonl",dict(round=server_round,**row))
        result = super().aggregate_train(server_round,replies+errors)
        # Independently verify the library's weighted aggregation.
        parts = [m.content["arrays"].to_numpy_ndarrays() for m in replies]
        for got, values in zip(result[0].to_numpy_ndarrays(),zip(*parts)):
            ref = np.average(values,axis=0,weights=[r["num-examples"] for r in self.rows])
            np.testing.assert_allclose(got,ref,rtol=1e-5,atol=1e-6)
        return result

@server.main()
def main(grid,context):
    cfg = dict(context.run_config)
    out = folder(cfg)
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy(ROOT/"pyproject.toml",out)
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    count = len(list(grid.get_node_ids()))
    if not 2<=count<=4:
        raise ValueError(count)
    if cfg["hardware"]:
        append(out/"counters.jsonl",info(cfg,True))
    avg = LoggedAvg(min_available_nodes=count,min_train_nodes=count,
                    fraction_evaluate=0.0,weighted_by_key="num-examples")
    avg.out,avg.count = out,count
    avg.hardware = cfg["hardware"]
    test = read("test")
    def evaluate(r,arrays):
        p = arrays.to_numpy_ndarrays()
        loss,acc = Model(p).evaluate(*test)
        rows = avg.rows if r else []
        row = dict(round=r,loss=float(loss),acc=float(acc),test=len(test[1]),
                   delta=float(delta_norm(p,avg.old)) if r else 0,
                   ms=(time.perf_counter()-avg.start_time)*1000 if r else 0,
                   tx=sum(v["tx"] for v in rows),rx=sum(v["rx"] for v in rows),
                   participants=len(rows),model_bytes=2*len(pack(p))*len(rows))
        append(out/"rounds.jsonl",row)
        (out/f"global-{r}.bin").write_bytes(pack(p))
        return MetricRecord({"accuracy":float(acc),"loss":float(loss)})
    avg.start(grid=grid,initial_arrays=ArrayRecord(init_weights(cfg["seed"])),
              train_config=ConfigRecord(cfg),num_rounds=cfg["rounds"],evaluate_fn=evaluate,timeout=90)
    if cfg["hardware"]:
        append(out/"counters.jsonl",info(cfg))

