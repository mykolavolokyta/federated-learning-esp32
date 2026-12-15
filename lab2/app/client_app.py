import os
import time
from pathlib import Path
import numpy as np
from flwr.app import ArrayRecord, Error, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from fl_model_ref import Model, Rng, parse_data_file, normalize, delta_norm

app = ClientApp()

def local_fit(node,cfg,params):
    epochs,lr,batch = cfg["local-epochs"],cfg["lr"],cfg["batch-size"]
    if node["backend"]=="serial":
        from board import Board
        if batch!=16:
            raise ValueError("Firmware requires batch-size=16")
        b=Board(node["device-port"],Path(os.environ["LAB_RESULTS"])/cfg["output"]/"usb.log")
        try:
            updated,d=b.round(params,epochs,lr)
            return updated,d["train"],d["fit"],d["val"],d["tx"],d["rx"]
        finally:
            b.close()
    if node["backend"]!="sim":
        raise ValueError("Unknown backend")
    x,y=parse_data_file((Path(os.environ["LAB_DATA"])/node["data-path"]).read_bytes())
    x=normalize(x)
    idx=np.arange(len(y))
    Rng(12345).shuffle(idx)
    tr,val=np.split(idx,[len(y)-len(y)//5])
    model=Model(params)
    a,b=x[tr],y[tr]
    start=time.perf_counter()
    fit=model.fit(a,b,epochs,lr,batch,1)
    fit["ms"]=(time.perf_counter()-start)*1000
    loss,acc=model.evaluate(x[val],y[val])
    return model.get(),len(tr),fit,dict(loss=loss,acc=acc),0,0

@app.train()
def train(msg,context):
    node=context.node_config
    i=int(node["partition-id"])
    p=msg.content["arrays"].to_numpy_ndarrays()
    try:
        new,n,fit,val,tx,rx=local_fit(node,context.run_config,p)
    except (OSError,ValueError,TimeoutError,KeyError) as exc:
        print(f"Client {i} failed: {exc}",flush=True)
        return Message(error=Error(code=1,reason=f"client {i}: {type(exc).__name__}"),reply_to=msg)
    metrics=MetricRecord({"client":i,"num-examples":n,"ms":float(fit["ms"]),
        "acc":float(fit["acc"]),"loss":float(fit["loss"]),"val-acc":float(val["acc"]),
        "delta":float(delta_norm(new,p)),"tx":tx,"rx":rx})
    return Message(content=RecordDict({"arrays":ArrayRecord(new),"metrics":metrics}),reply_to=msg)
