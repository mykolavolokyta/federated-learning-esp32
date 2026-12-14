"""USB client and single round smoke test."""
import argparse
import base64
import math
import time
import zlib
from pathlib import Path

import serial
from fl_model_ref import init_weights, pack, unpack, delta_norm


class Board:
    def __init__(self, port, logfile):
        self.port = serial.Serial(None, 115200, timeout=0.5, write_timeout=3)
        self.port.port = port
        self.port.dtr = self.port.rts = False
        self.port.open()
        self.log = open(logfile, "a", encoding="utf8")
        self.tx = self.rx = 0
        time.sleep(.25)
        self.port.reset_input_buffer()

    def close(self):
        self.port.close()
        self.log.close()

    def send(self, line):
        raw = (line + "\n").encode("ascii")
        self.tx += self.port.write(raw)
        print(time.time_ns(), ">", line, file=self.log, flush=True)

    def request(self, cmd, payload=None):
        self.send(cmd)
        chunks = []
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            raw = self.port.readline()
            if not raw:
                continue
            self.rx += len(raw)
            line = raw.decode("ascii", "replace").strip()
            print(time.time_ns(), "<", line, file=self.log, flush=True)
            if line.startswith("ERR"):
                raise ValueError(line)
            if line == "READY" and payload is not None:
                for i in range(0, len(payload), 1024):
                    self.send(payload[i:i+1024])
            if line.startswith("W "):
                chunks.append(line[2:])
            if line.startswith("OK "):
                fields = dict(s.split("=", 1) for s in line.split() if "=" in s)
                if cmd == "GETW":
                    blob = base64.b64decode("".join(chunks), validate=True)
                    if len(chunks)!=7 or len(blob)!=4840 or zlib.crc32(blob)!=int(fields["crc"],16):
                        raise ValueError("invalid weights")
                    return blob
                return fields
        raise TimeoutError(cmd)

    def round(self, params, epochs=3, lr=0.3):
        self.tx = self.rx = 0
        before = self.request("INFO")
        sent = pack(params)
        crc = f"{zlib.crc32(sent):08x}"
        ack = self.request("SETW "+crc, base64.b64encode(sent).decode())
        if ack["crc"] != crc:
            raise ValueError("SETW checksum")
        fit = self.request(f"FIT {epochs} {lr}")
        received = self.request("GETW")
        val = self.request("EVAL")
        updated = unpack(received)
        norm = float(delta_norm(updated, params))
        if not math.isclose(norm,float(fit["delta"]),rel_tol=1e-4,abs_tol=1e-6):
            raise ValueError("delta mismatch")
        return updated, dict(train=int(before["train"]), sent=len(sent), received=len(received),
                             fit=fit, val=val, host_delta=norm, tx=self.tx, rx=self.rx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--diagnose",action="store_true")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)
    board = Board(args.port,"results/usb.log")
    try:
        if args.diagnose:
            for cmd in ["INFO","CRC","heap","FIT 1 0.3","EVAL","FIT 4 0.3","EVAL","FIT 10 0.3","EVAL","heap"]:
                print(cmd,board.request(cmd))
        print(board.round(init_weights(1))[1])
        print("INFO",board.request("INFO"))
    finally:
        board.close()
