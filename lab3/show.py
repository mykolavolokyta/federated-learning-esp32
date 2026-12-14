"""Print compact excerpts from live or archived Flower and serial logs."""
from pathlib import Path
import sys, json
root=Path(__file__).resolve().parent/"results"
k,mode=sys.argv[1:3]
if "--replay" in sys.argv:
    root=root/"replay"
p=root/k/"F"
cfg=json.loads((p/"run.json").read_text())
print(f"{p.relative_to(root.parents[2] if root.name=='replay' else root.parents[1]).as_posix()}    ESP32-S3   {cfg['port']}   {cfg['rounds']} rounds x {cfg['epochs_per_step']} epochs")
print("-"*77)
if mode=="S1":
    print("ServerApp     server.log + rounds.jsonl     test.bin")
    rows=[json.loads(line) for line in (p/"rounds.jsonl").read_text().splitlines()]
    lines=(p/"server.log").read_text().splitlines()
    for row,line in list(zip(rows[1:],lines))[-12:]:
        print(f"{line.split(', nodes')[0]:44s}   accuracy={row['acc']:.2%}")
elif mode=="S2":
    for line in (p/"usb.log").read_text().splitlines():
        if "< EV " in line:print(line.split("< ")[1])
        if "op=getw" in line:break
elif mode=="S3":
    print("run.json  INFO counters")
    for name in ("before","after"):
        info=cfg[name]
        print(name, "fw",info["fw"],"samples",info["n"])
        for field in ["fits","setw","getw","rx_weights","tx_weights"]:
            print("  ",field,info[field])
elif mode=="S4":
    print("K3/eval.log     SETW + EVAL on device")
    for name,entry in json.loads((root/k/"eval.json").read_text()).items():
        print(name,entry["crc"])
        print("  ",entry["eval"])
