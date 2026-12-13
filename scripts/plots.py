"""Графики для отчёта. Все примеры относятся к seed 42."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from scripts.evaluate import write
from src.data import load_raw, split
from src.distribution import density, forecast

FIG = Path("results/figures")
MET = Path("results/metrics")
INK, BLUE, ORANGE, GRAY = "#192f40", "#126890", "#bc481c", "#647585"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
                     "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "legend.frameon": False, "axes.axisbelow": True, "axes.titleweight": "bold"})


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def series(rows, name):
    return np.array([float(r[name]) for r in rows])


def finish(fig, filename):
    for ax in fig.axes:
        ax.grid(axis="y", color="#dce4e8", lw=.65)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / filename, dpi=230, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def history():
    fig, axes = plt.subplots(1, 2, figsize=(7.85, 3.03), layout="constrained")
    for ax, key, title in zip(axes, ("point_hr", "k5_hr"), ("Точечная модель", "Смесь, K = 5")):
        r = read(Path("results/logs") / f"{key}_s42.csv")
        x = series(r, "epoch")
        for field, color, name in (("train_loss", BLUE, "Обучение"), ("val_loss", ORANGE, "Валидация")):
            loss = series(r, field)
            if key == "point_hr":
                loss = loss ** 0.5
            ax.plot(x, loss, color=color, label=name, lw=1.9)
        idx = loss.argmin()
        ax.scatter(x[idx], loss[idx], color=INK, s=24, zorder=5)
        ax.axvline(x[idx], ls=":", lw=1, color=INK)
        ax.set(title=title, xlabel="Эпоха", ylabel="RMSE, прокатов" if key == "point_hr" else "NLL")
        ax.legend(fontsize=9.6, loc="upper right")
    finish(fig, "learning.png")


def temporal():
    r = read(MET / "predictions/k5_hr_s42.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.65), sharey=True, layout="constrained")
    for ax, day, title in zip(axes, ("2012-10-10", "2012-11-23"),
                              ("10 октября, среда", "23 ноября, пятница")):
        rows = [x for x in r if x["date"] == day]
        x = series(rows, "hr")
        for level, color in [(95, "#dceef6"), (80, "#94cce3")]:
            ax.fill_between(x, series(rows, f"lo{level}"), series(rows, f"hi{level}"),
                            color=color, label=f"{level}%")
        ax.plot(x, series(rows, "mean"), color=BLUE, lw=1.8, label="Среднее")
        ax.plot(x, series(rows, "cnt"), color=ORANGE, marker="o", ms=3.1, lw=1.3, label="Факт")
        ax.set(title=title, xticks=[0, 4, 8, 12, 16, 20, 23], xlabel="Час", ylim=(0, 1100), xlim=(0, 23))
    axes[0].set_ylabel("Число прокатов")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    finish(fig, "days.png")


def calibration():
    summary = read(MET / "summary.csv")
    fig, ax = plt.subplots(figsize=(7.9, 3.5), layout="constrained")
    for key, name, color in [("k5_hr", "С часом", BLUE), ("k5_nohr", "Без часа", ORANGE)]:
        rows = [r for r in summary if r["model"] == key and r["group"].startswith("hr")]
        for level, style in [(95, "-"), (80, "--")]:
            ax.plot(range(24), series(rows, f"cov{level}"), ls=style, color=color,
                    label=f"{name}, {level}%", lw=1.9, marker="o" if level == 95 else None, ms=3)
    for level in [80, 95]:
        ax.axhline(level, color=GRAY, lw=1, ls=":")
    ax.set(xlabel="Час суток", ylabel="Покрытие, %", ylim=(0, 103),
           yticks=[0, 20, 40, 60, 80, 95], xticks=range(0, 24, 2), xlim=(0, 23))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9.8)
    finish(fig, "coverage.png")


def densities():
    rows = [r for r in split(load_raw())[2] if r["dteday"] == "2012-10-10" and r["hr"] in ("3", "8")]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.05), layout="constrained")
    table = []
    for ax, hour, idx, end, title in zip(axes, ("hr", "hr", "nohr"), (0, 1, 1), (18, 1100, 1100),
                                          ("03:00, код 2", "08:00, код 1", "Без часа, код 1")):
        run = f"k5_{hour}_s42"
        _, params = forecast(f"checkpoints/{run}/best.pt", rows)
        grid = torch.linspace(0, end, 1501, dtype=torch.float64)
        curve = density(grid, tuple(t.double() for t in params))[idx].numpy()
        x = grid.numpy()
        table.extend(dict(run=run, date=rows[idx]["dteday"], hr=rows[idx]["hr"], y=a, pdf=b)
                     for a, b in zip(x, curve))
        ax.fill_between(x, curve, color="#d5eaf2")
        ax.plot(x, curve, color=BLUE, lw=1.6)
        ax.axvline(int(rows[idx]["cnt"]), color=ORANGE, lw=1.5, ls="--")
        ax.set(xlim=(0, end), ylim=(0, None), title=title, xlabel="Прокаты")
        ax.set_xticks([0, 6, 12, 18] if end == 18 else [0, 300, 600, 900])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.3g}".replace(".", ",")))
        ax.tick_params(labelsize=9.0)
    axes[0].set_ylabel("Плотность")
    write(MET / "densities.csv", table)
    finish(fig, "density.png")


def daily_profile():
    groups = split(load_raw())
    fig, ax = plt.subplots(figsize=(7.85, 2.85), layout="constrained")
    data = []
    for part, name, color in zip(groups, ("Обучение", "Валидация", "Тест"), (INK, ORANGE, BLUE)):
        avg = [np.mean([int(r["cnt"]) for r in part if int(r["hr"]) == h and r["workingday"] == "1"])
               for h in range(24)]
        data.extend(dict(split=name, hour=h, average=a) for h, a in enumerate(avg))
        ax.plot(range(24), avg, color=color, label=name, lw=1.9, marker="o", ms=3)
    ax.set(xlabel="Час рабочего дня", ylabel="Прокатов в час", xticks=range(0, 24, 2),
           ylim=(0, None), xlim=(0, 23))
    ax.legend(loc="upper left", fontsize=9.5)
    write(MET / "profile.csv", data)
    finish(fig, "profile.png")


if __name__ == "__main__":
    torch.set_num_threads(1)
    daily_profile()
    history()
    temporal()
    calibration()
    densities()
