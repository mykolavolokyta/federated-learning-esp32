"""Generate four FLDS partitions, verify the common test and measure class skew."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
CODE = BASE.parent / "code"
sys.path.insert(0, str(CODE / "host"))
from fl_model_ref import parse_data_file


def rows(path):
    x, y = parse_data_file(path.read_bytes())
    return [a.tobytes() + bytes([b]) for a, b in zip(x, y)]


def prepare():
    results = BASE / "results"
    results.mkdir(exist_ok=True)
    test = CODE / "data/test.bin"
    test_hash = hashlib.sha256(test.read_bytes()).hexdigest()
    reference = sorted(r for i in range(4) for r in rows(CODE / f"data/data_{i}.bin"))
    assert not set(reference).intersection(rows(test))
    table = []
    for k, alpha in enumerate([None, "1.0", "0.3", "0.1"], 1):
        path = BASE / "data" / f"K{k}"
        args = ["--iid"] if alpha is None else ["--alpha", alpha]
        subprocess.run([sys.executable, str(CODE / "host/make_data.py"), "--seed", "0",
                        "--out", str(path), *args], check=True)
        assert (path / "test.bin").read_bytes() == test.read_bytes()
        shards = [path / f"data_{i}.bin" for i in range(4)]
        assert sorted(r for shard in shards for r in rows(shard)) == reference
        if k == 3:
            for shard in shards:
                assert shard.read_bytes() == (CODE / "data" / shard.name).read_bytes()
        hist = np.array([np.bincount(parse_data_file(s.read_bytes())[1], minlength=10)
                         for s in shards])
        for i, h in enumerate(hist):
            n = int(h.sum())
            tvd = np.abs(h / n - hist.sum(axis=0) / hist.sum()).sum() / 2
            table.append([f"K{k}", i, n, n-n//5, n//5, np.count_nonzero(h),
                          f"{tvd:.6f}", *h, test_hash])
    with (results / "skew.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["config", "node", "n", "train", "val", "classes", "TVD", *range(10), "test_sha256"])
        w.writerows(table)
    print("Verified K3, common test SHA-256", test_hash)
    for row in table[::4]:
        print(row[:7])


if __name__ == "__main__":
    prepare()
