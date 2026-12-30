"""Writes the completion index from the libraries that really ship in the app."""
import inspect, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/app/src/main/python")
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, lab
from lowrank import compat
compat.install()
JUNK = set("Any Callable Dict List Optional Tuple Union Set TYPE_CHECKING Tensor_ warnings math os sys".split())
def names(o, keep=lambda n, v: True):
    return sorted({n for n in dir(o) if not n.startswith("_") and n not in JUNK and keep(n, getattr(o, n, None)) and not inspect.ismodule(getattr(o, n, None))})
rows = {
    "torch": names(torch, lambda n, v: (callable(v) or isinstance(v, torch.dtype)) and not n.endswith("Storage") and not n.endswith("Type") and not n.startswith(("cudnn", "mkldnn", "fbgemm", "miopen", "quantized_"))) + ["cuda", "optim", "nn", "linalg", "utils", "fft", "autograd", "distributions"],
    "nn": names(nn, lambda n, v: inspect.isclass(v)) + ["functional", "init", "utils"],
    "F": names(F, lambda n, v: callable(v)),
    "x": names(torch.Tensor, lambda n, v: not n.startswith(("sparse_", "names", "rename", "is_mkl", "is_vul", "is_xpu", "is_meta"))),
    "optim": names(torch.optim, lambda n, v: inspect.isclass(v)) + ["lr_scheduler"],
    "linalg": names(torch.linalg, lambda n, v: callable(v)),
    "init": names(nn.init, lambda n, v: callable(v) and n.endswith("_")),
    "np": names(np, lambda n, v: callable(v) and n.islower())[:420],
    "lab": [n for n in names(lab) if n not in ("json", "time")],
}
with open(R + "/app/src/main/assets/api.txt", "w") as f:
    for k, v in rows.items():
        f.write(k + ": " + " ".join(v) + "\n")
print({k: len(v) for k, v in rows.items()})
