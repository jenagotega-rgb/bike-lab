"""Проверка исходного файла и кодирование по обучающему периоду."""
import csv
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
RAW = Path("data/hour.csv")
CAT = ["season", "mnth", "weekday", "weathersit"]
BINARY = ["yr", "holiday", "workingday"]
REAL = ["temp", "atemp", "hum", "windspeed"]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_raw():
    if RAW.exists():
        data = RAW.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                data = archive.read("hour.csv")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Контрольная сумма hour.csv не совпадает с исходной версией UCI.")
    if not RAW.exists():
        RAW.parent.mkdir(exist_ok=True)
        RAW.write_bytes(data)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    rows.sort(key=lambda r: (r["dteday"], int(r["hr"])))
    assert len(rows) == len({(r["dteday"], r["hr"]) for r in rows}) == 17379
    return rows


def split(rows):
    dates = sorted({r["dteday"] for r in rows})
    starts = [dates[round(len(dates) * f)] for f in (0.7, 0.85)]
    groups = [[], [], []]
    for r in rows:
        groups[sum(r["dteday"] >= s for s in starts)].append(r)
    return groups


def fit(rows, hour):
    cats = CAT + (["hr"] if hour else [])
    categories = {key: sorted({int(r[key]) for r in rows}) for key in cats}
    arr = np.array([[float(r[key]) for key in REAL] for r in rows])
    return dict(categories=categories, mean=arr.mean(0).tolist(), sd=arr.std(0).tolist(),
                scale=float(np.mean([float(r["cnt"]) for r in rows])))


def encode(rows, state):
    parts = []
    for key, levels in state["categories"].items():
        col = np.array([int(r[key]) for r in rows])
        parts.append(col[:, None] == levels)
    parts.append([[float(r[key]) for key in BINARY] for r in rows])
    values = np.array([[float(r[key]) for key in REAL] for r in rows])
    parts.append((values - state["mean"]) / state["sd"])
    return torch.tensor(np.column_stack(parts), dtype=torch.float32)


def tensors(rows, state):
    y = torch.tensor([float(r["cnt"]) for r in rows])
    return encode(rows, state), y


def prepare():
    groups = split(load_raw())
    info = {}
    for name, rows in zip(("train", "val", "test"), groups):
        info[name] = dict(start=rows[0]["dteday"], end=rows[-1]["dteday"],
                          days=len({r["dteday"] for r in rows}), n=len(rows))
    info.update(sha256=SHA256, url=URL)
    save_json("results/split.json", info)
    print(info)


if __name__ == "__main__":
    prepare()
