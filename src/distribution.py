"""Условное распределение числа прокатов после обратного преобразования."""
import math
from pathlib import Path

import torch

from src.data import encode
from src.models import DemandNet


def expected(out):
    log_w, mu, sd = (v.double() for v in out)
    return torch.logsumexp(log_w + mu + 0.5 * sd.square(), dim=-1).expm1()


def cdf(z, out):
    log_w, mu, sd = out
    return (log_w.exp() * torch.special.ndtr((z[..., None] - mu) / sd)).sum(-1)


def quantiles(out, probs=(.025, .10, .90, .975)):
    """Инверсия CDF бисекцией в шкале z. Возвращает [число строк, число уровней]."""
    log_w, mu, sd = (v.double() for v in out)
    log_w = log_w.log_softmax(-1)
    target = mu.new_tensor(probs)[:, None]
    if not ((target > 0) & (target < 1)).all():
        raise ValueError("Уровни должны строго лежать между нулём и единицей.")
    component_q = mu[None, :, :] + sd[None, :, :] * torch.special.ndtri(target)[..., None]
    left, right = component_q.amin(-1), component_q.amax(-1)
    for _ in range(45):
        mid = (left + right) / 2
        small = cdf(mid, (log_w, mu, sd)) < target
        left = torch.where(small, mid, left)
        right = torch.where(small, right, mid)
    return ((left + right) * 0.5).expm1().T


def density(y_grid, out):
    """Плотность по y с якобианом преобразования z = log(1+y)."""
    log_w, mu, sd = out
    z = torch.log1p(y_grid)[None, :, None]
    log_pdf = (log_w - sd.log())[:, None, :] - z - 0.5 * (
        (z - mu[:, None, :]) / sd[:, None, :]).square()
    return torch.exp(log_pdf).sum(-1) / math.sqrt(2 * math.pi)


def modes(out):
    """Число внутренних максимумов высотой от 10% глобального на отрезке [0, 1500]."""
    grid = torch.linspace(0, math.log1p(1500), 1025, dtype=torch.float64).expm1()
    counts = []
    for part in zip(*(v.double().split(96) for v in out)):
        pdf = density(grid, part)
        p = pdf[:, 1:-1]
        local = (p > pdf[:, :-2]) & (p > pdf[:, 2:]) & (p >= .1 * pdf.amax(-1, keepdim=True))
        counts.append(local.sum(-1))
    return torch.cat(counts)


@torch.no_grad()
def forecast(checkpoint, rows):
    ck = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
    m = ck["meta"]
    net = DemandNet(m["inputs"], m["k"], m["width"])
    net.load_state_dict(ck["weights"])
    out = net.eval()(encode(rows, ck["state"]))
    if not m["k"]:
        return {"mean": out * ck["state"]["scale"]}, None
    q = quantiles(out)
    result = dict(mean=expected(out), lo95=q[:, 0], lo80=q[:, 1], hi80=q[:, 2], hi95=q[:, 3])
    return result, out
