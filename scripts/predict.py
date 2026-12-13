"""Пример для одной строки UCI либо своего JSON с признаками."""
import argparse
import json
from pathlib import Path

import torch

from src.data import load_raw
from src.distribution import forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="checkpoints/k5_hr_s42/best.pt")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--date", default="2012-10-10")
    parser.add_argument("--hour", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.features:
        row = json.loads(args.features.read_text(encoding="utf-8"))
    else:
        row = next((r for r in load_raw() if r["dteday"] == args.date and
                    int(r["hr"]) == args.hour), None)
        if row is None:
            parser.error("В исходной таблице нет такого часа.")
    values, _ = forecast(args.weights, [row])
    print(json.dumps({key: round(v.item(), 2) for key, v in values.items()}, indent=2))


if __name__ == "__main__":
    main()
