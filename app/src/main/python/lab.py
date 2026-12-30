"""`import lab` inside the Bench: plots, tensor views, model maps, sweeps and small datasets."""
import json
import os
import time

_emit = None  # set by the runner


def _send(obj):
    if _emit is not None:
        _emit(json.dumps(obj))


def log(step, /, **values):
    """lab.log(i, loss=loss.item()) draws live curves, one line per keyword."""
    _send({"t": "plot", "x": float(step), "y": {k: float(v) for k, v in values.items()}})


def show(t, name="tensor"):
    """Draw a tensor as a heat grid."""
    from lowrank import inspectors
    d = inspectors.describe(t)
    d["name"] = name
    _send({"t": "show", "v": d})


def model(m, *inputs):
    """Run the model once and list every module with its output shape and parameter count."""
    import torch
    from lowrank import inspectors
    hooks = []

    def hook(mod, _in, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        mod._lr_out = list(o.shape) if isinstance(o, torch.Tensor) else None
    for s in m.modules():
        hooks.append(s.register_forward_hook(hook))
    try:
        with torch.no_grad():
            m(*inputs)
    finally:
        for h in hooks:
            h.remove()
    d = inspectors.module(m)
    d["name"] = type(m).__name__
    _send({"t": "show", "v": d})


def sweep(fn, **grid):
    """lab.sweep(train, lr=[.1, .01]) runs fn once per setting and overlays the curves.

    fn(**setting) should return a list of numbers (for example the loss at each step).
    """
    import itertools
    keys = list(grid)
    results = {}
    for combo in itertools.product(*(grid[k] for k in keys)):
        setting = dict(zip(keys, combo))
        label = ", ".join("%s=%s" % kv for kv in setting.items())
        t0 = time.perf_counter()
        curve = [float(v) for v in fn(**setting)]
        results[label] = curve
        for i, v in enumerate(curve):
            _send({"t": "plot", "x": float(i), "y": {label: v}})
        print("%-28s final %.4g   %.2fs" % (label, curve[-1] if curve else float("nan"), time.perf_counter() - t0))
    return results


def profile(fn, repeat=3):
    """Time fn op by op with PyTorch's own profiler."""
    import torch
    fn()
    with torch.autograd.profiler.profile() as p:
        for _ in range(repeat):
            fn()
    rows = sorted(p.key_averages(), key=lambda e: -e.self_cpu_time_total)[:14]
    total = sum(e.self_cpu_time_total for e in p.key_averages()) or 1
    _send({"t": "profile", "rows": [{"op": e.key, "us": e.self_cpu_time_total / repeat,
                                     "n": e.count // repeat, "share": e.self_cpu_time_total / total} for e in rows]})
    for e in rows[:8]:
        print("%-28s %9.1f us  x%d" % (e.key[:28], e.self_cpu_time_total / repeat, e.count // repeat))


def text():
    """A small public-domain corpus for character-level language models."""
    with open(os.path.join(os.path.dirname(__file__), "lowrank", "corpus.txt"), encoding="utf-8") as f:
        return f.read()


def digits(split="train"):
    """8x8 handwritten digits (UCI). Returns x in [0, 1] shaped (N, 1, 8, 8) and integer labels."""
    import numpy as np
    import torch
    z = np.load(os.path.join(os.path.dirname(__file__), "lowrank", "digits.npz"))
    x = torch.from_numpy(z["x"].astype("float32") / 16.0).view(-1, 1, 8, 8)
    y = torch.from_numpy(z["y"].astype("int64"))
    return (x[:1500], y[:1500]) if split == "train" else (x[1500:], y[1500:])


def moons(n=256, noise=0.1, seed=0):
    """Two interleaved half circles: x (n, 2), y (n,)."""
    import math
    import torch
    g = torch.Generator().manual_seed(seed)
    k = n // 2
    a = torch.rand(k, generator=g) * math.pi
    b = torch.rand(n - k, generator=g) * math.pi
    x = torch.cat([torch.stack([a.cos(), a.sin()], 1), torch.stack([1 - b.cos(), 0.5 - b.sin()], 1)])
    x = x + noise * torch.randn(x.shape, generator=g)
    y = torch.cat([torch.zeros(k), torch.ones(n - k)]).long()
    p = torch.randperm(n, generator=g)
    return x[p], y[p]
