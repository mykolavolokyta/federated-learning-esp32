from pathlib import Path
import numpy as np
from fl_model_ref import normalize, parse_data_file, Rng

DATA = Path(__file__).resolve().parents[1] / "data"

def read(name):
    x, y = parse_data_file((DATA / (name + ".bin")).read_bytes())
    return normalize(x), y

def split(i):
    x, y = read(f"data_{i}")
    idx = np.arange(len(y))
    Rng(12345).shuffle(idx)
    a, b = np.split(idx, [len(idx) - len(idx)//5])
    return x[a], y[a], x[b], y[b]

