"""Train centralized and simulated local baselines on the four splits."""
import hashlib
import json
import zlib
import numpy as np
from prepare import BASE
from fl_model_ref import Model, Rng, normalize, parse_data_file, pack


def read(path):
    x, y = parse_data_file(path.read_bytes())
    return normalize(x), y


def train_part(path):
    x, y = read(path)
    idx = np.arange(len(y))
    Rng(12345).shuffle(idx)
    tr = idx[:len(y) - len(y)//5]
    return x[tr], y[tr]


def metrics(m, test):
    x, y = test
    loss, acc = m.evaluate(x, y)
    pred = m._logits(x)[0].argmax(1)
    return dict(loss=float(loss), acc=float(acc), classes=[
        float(np.mean(pred[y == c] == c)) for c in range(10)])


def run(k, node=None):
    path = BASE / "data" / k
    test = read(path / "test.bin")
    parts = [train_part(path / f"data_{i}.bin") for i in range(4)]
    counts = [len(y) for x, y in parts]
    name = "C" if node is None else f"L{node}"
    if node is None:
        x, y = [np.concatenate(seq) for seq in zip(*parts)]
        assert len(y) == sum(counts)
    else:
        x, y = parts[node]
    out = BASE / "results" / k / name
    out.mkdir(parents=True, exist_ok=True)
    model = Model(seed=1)
    crc = f"{zlib.crc32(pack(model.get())):08x}"
    assert crc == "f8692cac"
    e = 1 if node is None else 3
    config = dict(config=k, mode=name, backend="sim", initial_crc=crc,
                  test_sha256=hashlib.sha256((path / "test.bin").read_bytes()).hexdigest(),
                  counts=counts, train=len(y), seed=1, lr=0.3, batch=16, epochs=30,
                  epochs_per_step=e, fit_seed="1 + epoch_index" if node is None else 1)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    with (out / "metrics.jsonl").open("w") as f:
        for epoch in range(0, 31, e):
            if epoch:
                model.fit(x, y, e, 0.3, 16, epoch if node is None else 1)
            row = dict(epoch=epoch, **metrics(model, test))
            print(json.dumps(row, allow_nan=False), file=f)
    (out / "final.bin").write_bytes(pack(model.get()))
    print(k, name, len(y), round(row["acc"], 5))


if __name__ == "__main__":
    for i in range(1, 5):
        for node in (None, 1, 2, 3):
            run(f"K{i}", node)
