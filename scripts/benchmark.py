"""Сравнить время шага на реальном батче без чтения с диска."""
import platform
import time

import torch

from src.data import fit, load_raw, save_json, split, tensors
from src.models import DemandNet, objective


def measure(device, x, y):
    torch.manual_seed(17)
    net = DemandNet(x.shape[1], 3).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    x, y = x.to(device), y.to(device)

    def steps(n):
        for i in range(n):
            start = (i % 47) * 256
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x[start:start+256]), y[start:start+256], 3, 1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()

    steps(50)
    start = time.perf_counter()
    steps(300)
    return 1000 * (time.perf_counter() - start) / 300


if __name__ == "__main__":
    torch.set_num_threads(1)
    train = split(load_raw())[0]
    x, y = tensors(train, fit(train, True))
    result = dict(cpu=platform.processor(), torch=str(torch.__version__),
                  python=platform.python_version(), cpu_ms=measure("cpu", x, y))
    if torch.cuda.is_available():
        result.update(gpu=torch.cuda.get_device_name(0), gpu_ms=measure("cuda", x, y))
    print(result)
    save_json("results/benchmark.json", result)
