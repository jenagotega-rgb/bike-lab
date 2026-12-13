"""Сначала подбор по валидации, затем независимые повторы. Тест не оценивается."""
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from src.data import fit, load_raw, save_json, split, tensors
from src.models import DemandNet, objective

CONFIG = Path("configs/study.json")


def label(k, hour):
    return ("point" if k == 0 else f"k{k}") + ("_hr" if hour else "_nohr")


def atomic_save(payload, path):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def run(cfg, k, hour, seed, lr, state, data, root, pilot=False, resume=False,
        stop_at=None):
    name = label(k, hour) + (f"_lr{lr}" if pilot else f"_s{seed}")
    folder = root / ("results/tuning" if pilot else "results/logs")
    folder.mkdir(parents=True, exist_ok=True)
    save_dir = root / "checkpoints" / name
    if not pilot:
        save_dir.mkdir(parents=True, exist_ok=True)
    last = save_dir / "last.pt"
    log = folder / (name + ".csv")
    x, y, xv, yv = data
    scale = state["scale"]
    device = cfg["device"]
    torch.manual_seed(seed)
    net = DemandNet(x.shape[1], k, cfg["width"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=4, threshold=0, min_lr=1e-5)
    meta = dict(id=name, k=k, hour=hour, seed=seed, lr=lr, inputs=x.shape[1],
                width=cfg["width"], parameters=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                device=device, config=cfg)
    best, best_epoch, start, step, elapsed = math.inf, 0, 0, 0, 0.0
    history = []
    if resume and not pilot and last.exists():
        snap = torch.load(last, map_location="cpu", weights_only=True)
        if snap["meta"] != meta or snap["state"] != state:
            raise ValueError(f"{name}: конфигурация изменилась")
        net.load_state_dict(snap["weights"])
        opt.load_state_dict(snap["optimizer"])
        scheduler.load_state_dict(snap["scheduler"])
        torch.set_rng_state(snap["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(snap["cuda_rng"])
        start, step = snap["epoch"], snap["step"]
        best, best_epoch = snap["best"], snap["best_epoch"]
        elapsed, history = snap["elapsed"], snap["history"]
    with log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "updates", "lr", "train_loss", "val_loss",
                         "val_mae", "seconds", "utc"])
        writer.writerows(history)
        for epoch in range(start + 1, (stop_at or cfg["epochs"]) + 1):
            if epoch - 1 - best_epoch >= cfg["patience"]:
                break
            tic = time.perf_counter()
            net.train()
            rate = opt.param_groups[0]["lr"]
            total = torch.zeros((), device=device)
            for batch in torch.randperm(len(x), device=device).split(cfg["batch"]):
                opt.zero_grad(set_to_none=True)
                loss = objective(net(x[batch]), y[batch], k, scale)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
                opt.step()
                total += loss.detach() * len(batch)
                step += 1
            net.eval()
            with torch.no_grad():
                out = net(xv)
                score = objective(out, yv, k, scale).item()
                if k:
                    log_w, mu, sd = out
                    pred = torch.logsumexp(log_w + mu + 0.5 * sd.square(), -1).expm1()
                else:
                    pred = out * scale
                mae = (pred - yv).abs().mean().item()
            if not all(math.isfinite(v) for v in (score, mae, total.item())):
                raise FloatingPointError(f"{name} epoch {epoch}")
            scheduler.step(score)
            improved = score < best
            if improved:
                best, best_epoch = score, epoch
            seconds = time.perf_counter() - tic
            elapsed += seconds
            row = [epoch, step, rate, total.item() / len(x), score, mae, seconds,
                   datetime.now(timezone.utc).isoformat()]
            writer.writerow(row)
            file.flush()
            history.append(row)
            if not pilot:
                state_dict = dict(weights=net.state_dict(), meta=meta, state=state,
                                  epoch=epoch, step=step, best=best, best_epoch=best_epoch)
                if improved:
                    atomic_save(state_dict, save_dir / "best.pt")
                atomic_save(dict(**state_dict, optimizer=opt.state_dict(),
                                 scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                                 cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
                                 elapsed=elapsed, history=history), last)
    summary = dict(**meta, best=best, best_epoch=best_epoch, epochs=len(history),
                   steps=step, seconds=elapsed)
    print(f"{name:18s} lr={lr} best={best:.5f} epoch={best_epoch}/{len(history)} "
          f"time={elapsed:.2f}s", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fixed", action="store_true", help="Взять ранее подобранные скорости")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    train, val, _ = split(load_raw())
    choice = args.root / "results/selection.json"
    tuning = json.loads(choice.read_text()) if args.fixed else {}
    runs = []
    for k, hour in cfg["models"]:
        state = fit(train, hour)
        data = tuple(t.to(cfg["device"]) for t in (*tensors(train, state), *tensors(val, state)))
        key = label(k, hour)
        if not args.fixed:
            trials = [run(cfg, k, hour, cfg["selection_seed"], lr, state, data,
                          args.root, pilot=True) for lr in cfg["rates"]]
            tuning[key] = dict(lr=min(trials, key=lambda a: a["best"])["lr"], trials=trials)
            save_json(choice, tuning)
        for seed in cfg["seeds"]:
            runs.append(run(cfg, k, hour, seed, tuning[key]["lr"], state, data,
                            args.root, resume=args.resume))
            save_json(args.root / "results/runs.json", runs)


if __name__ == "__main__":
    main()
