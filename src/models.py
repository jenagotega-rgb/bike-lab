"""Общий MLP и выходные слои для разного числа компонент."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class DemandNet(nn.Module):
    def __init__(self, inputs, k=0, width=96):
        super().__init__()
        self.k = k
        self.body = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU())
        self.head = nn.Linear(width, {0: 1, 1: 2}.get(k, 3 * k))
        if k > 1:
            with torch.no_grad():
                self.head.bias[:k].copy_(torch.linspace(-1, 1, k))

    def forward(self, x):
        out = self.head(self.body(x))
        if self.k == 0:
            return out[:, 0]
        mu, raw = out[:, :self.k], out[:, self.k:2*self.k]
        log_w = (F.log_softmax(out[:, 2*self.k:], dim=-1) if self.k > 1
                 else torch.zeros_like(mu))
        return log_w, mu + 4.5, F.softplus(raw) + 0.03


def objective(output, y, k, scale):
    if k == 0:
        return F.mse_loss(output * scale, y)
    log_w, mu, sd = output
    z = torch.log1p(y[:, None])
    nll = 0.5 * ((z - mu) / sd).square() + sd.log() + 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(log_w - nll, dim=-1).mean()
