"""Оценка лучших по валидации весов, построчные прогнозы и агрегаты."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from scripts.train import label
from src.data import load_raw, split
from src.distribution import forecast, modes
from src.models import objective

OUT = Path("results/metrics")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(key for r in rows for key in r))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def scores(y, pred, out, mask):
    err = pred["mean"][mask] - y[mask]
    s = dict(n=int(mask.sum()), mae=err.abs().mean().item(),
             rmse=err.square().mean().sqrt().item(), bias=err.mean().item())
    if out is not None:
        part = tuple(t[mask].double() for t in out)
        s["nll"] = objective(part, y[mask], part[0].shape[1], 1.).item()
        for level in (80, 95):
            a, b = pred["lo" + str(level)][mask], pred["hi" + str(level)][mask]
            s["cov" + str(level)] = 100 * ((y[mask] >= a) & (y[mask] <= b)).double().mean().item()
            s["width" + str(level)] = (b - a).mean().item()
        s["multi_pct"] = 100 * (pred["modes"][mask] > 1).double().mean().item()
    return s


def main():
    torch.set_num_threads(1)
    cfg = json.loads(Path("configs/study.json").read_text())
    rows = split(load_raw())[2]
    y = torch.tensor([float(r["cnt"]) for r in rows], dtype=torch.float64)
    hr = torch.tensor([int(r["hr"]) for r in rows])
    wd = torch.tensor([bool(int(r["workingday"])) for r in rows])
    peak = wd & torch.isin(hr, torch.tensor(cfg["peak_hours"]))
    groups = {"test": torch.ones_like(peak), "peak": peak, "rest": ~peak}
    groups.update({f"hr{h:02d}": hr == h for h in range(24)})
    groups.update({f"month{m}": torch.tensor([int(r["mnth"]) == m for r in rows])
                   for m in range(9, 13)})
    runs = {r["id"]: r for r in json.loads(Path("results/runs.json").read_text())}
    details, summary = [], []
    for k, hour in cfg["models"]:
        key = label(k, hour)
        group_scores = {name: [] for name in groups}
        for seed in cfg["seeds"]:
            run_id = f"{key}_s{seed}"
            r = runs[run_id]
            pred, out = forecast(Path("checkpoints") / run_id / "best.pt", rows)
            if out is not None:
                pred["modes"] = modes(out)
                assert (pred["lo95"] <= pred["lo80"]).all()
                assert (pred["hi95"] >= pred["hi80"]).all()
            assert all(torch.isfinite(t).all() for t in pred.values())
            table = [dict(date=row["dteday"], hr=row["hr"], cnt=row["cnt"],
                          peak=int(peak[i]), **{col: v[i].item() for col, v in pred.items()})
                     for i, row in enumerate(rows)]
            write(OUT / "predictions" / f"{run_id}.csv", table)
            for name, mask in groups.items():
                metrics = scores(y, pred, out, mask)
                if name == "test":
                    metrics.update({col: r[col] for col in
                                    ("best_epoch", "epochs", "steps", "seconds", "best")})
                details.append(dict(run=run_id, group=name, **metrics))
                group_scores[name].append(metrics)
        for group, s in group_scores.items():
            row = dict(model=key, group=group, n=s[0]["n"], params=r["parameters"], lr=r["lr"])
            for col in s[0]:
                if col != "n":
                    values = [r0[col] for r0 in s]
                    row[col] = mean(values)
                    row[col + "_sd"] = stdev(values)
            summary.append(row)
            if group == "test":
                print(key, "MAE", round(row["mae"], 2), "NLL", round(row.get("nll", 0), 3))
    write(OUT / "runs.csv", details)
    write(OUT / "summary.csv", summary)
    base = []
    for name, part in zip(("train", "val", "test"), split(load_raw())):
        arr = np.array([int(r["cnt"]) for r in part])
        base.append(dict(split=name, n=len(arr), mean=arr.mean(), sd=arr.std(ddof=1),
                         median=np.median(arr), min=arr.min(), max=arr.max()))
    write(OUT / "demand.csv", base)


if __name__ == "__main__":
    main()
