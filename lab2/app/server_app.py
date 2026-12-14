import json
import os
import time
from pathlib import Path
import numpy as np
from flwr.app import ArrayRecord, MetricRecord
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg
from fl_model_ref import Model, init_weights, pack
from fl_data import read

app = ServerApp()

def log(path, row):
    with path.open("a",encoding="utf8") as f:
        print(json.dumps(row,allow_nan=False),file=f)

class Strategy(FedAvg):
    rows=[]
    def configure_train(self,server_round,arrays,config,grid):
        if server_round>1:
            self.min_available_nodes=self.min_train_nodes=1
        messages=list(super().configure_train(server_round,arrays,config,grid))
        self.sent=len(messages)
        return messages

    def aggregate_train(self,server_round,replies):
        all_msgs=list(replies)
        good=[m for m in all_msgs if not m.has_error()]
        bad=[m for m in all_msgs if m.has_error()]
        good.sort(key=lambda m:m.content["metrics"]["client"])
        self.rows=[dict(m.content["metrics"],node=str(m.metadata.src_node_id)) for m in good]
        errors=[str(m.error) for m in bad]
        missing=self.sent-len(all_msgs)
        if errors or missing:
            log(self.out/"failures.jsonl",dict(round=server_round,errors=errors,missing=missing))
        ids=[v["client"] for v in self.rows]
        if not ids or len(ids)!=len(set(ids)):
            raise RuntimeError("Empty or duplicate responses")
        for row in self.rows:
            log(self.out/"clients.jsonl",dict(round=server_round,**row))
        line=f"Round {server_round}: received {len(good)} results and {len(bad)+missing} failures, nodes={[v['node'] for v in self.rows]}"
        print(line,flush=True)
        with (self.out/"server.log").open("a") as f:
            print(line,file=f)
        return super().aggregate_train(server_round,good+bad)

@app.main()
def main(grid,context):
    cfg=dict(context.run_config)
    out=Path(os.environ["LAB_RESULTS"])/cfg["output"]
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    x,y=read("test")
    n=cfg["min-nodes"]
    avg=Strategy(min_train_nodes=n,min_available_nodes=n,fraction_evaluate=0,weighted_by_key="num-examples")
    avg.out=out
    def evaluate(i,arrays):
        p=arrays.to_numpy_ndarrays()
        model=Model(p)
        loss,acc=model.evaluate(x,y)
        pred=model._logits(x)[0].argmax(axis=1)
        classes=[float((pred[y==k]==k).mean()) for k in range(10)]
        blob=pack(p)
        (out/f"global-{i}.bin").write_bytes(blob)
        sent=avg.sent if i else 0
        row=dict(round=i,acc=float(acc),loss=float(loss),classes=classes,
                 sent=sent,received=len(avg.rows),model_bytes=len(blob)*(sent+len(avg.rows)))
        log(out/"rounds.jsonl",row)
        print(f"Round {i}: accuracy={acc:.2%}, classes 2/5/8: {classes[2]:.2%} {classes[5]:.2%} {classes[8]:.2%}",flush=True)
        if i and i==cfg["pause-after"]:
            print("Round complete. Waiting for continuation.",flush=True)
            deadline=time.monotonic()+180
            while not (out/"continue").exists() and time.monotonic()<deadline:
                time.sleep(.25)
            if not (out/"continue").exists():
                raise TimeoutError("No confirmation")
        return MetricRecord({"accuracy":float(acc),"loss":float(loss)})
    avg.start(grid=grid,initial_arrays=ArrayRecord(init_weights(cfg["seed"])),
              num_rounds=cfg["num-server-rounds"],evaluate_fn=evaluate,timeout=60)

