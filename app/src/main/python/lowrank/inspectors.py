"""Turn live Python objects into small JSON summaries the interface can draw."""
import math
import types


def _num(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return float("%.5g" % v)


def grid(t, limit=24):
    """At most limit x limit values from the last two axes of the first slice."""
    import torch
    x = t.detach()
    if x.is_complex():
        x = x.abs()
    x = x.to(torch.float32)
    while x.dim() > 2:
        x = x[0]
    if x.dim() == 0:
        x = x.view(1, 1)
    elif x.dim() == 1:
        x = x.view(1, -1)
    r, c = x.shape
    if r == 0 or c == 0:
        return None
    x = x[: min(r, limit), : min(c, limit)]
    return {"rows": x.shape[0], "cols": x.shape[1], "of": [r, c],
            "v": [_num(a) for a in x.reshape(-1).tolist()]}


def tensor(t, preview=True):
    import torch
    d = {"kind": "tensor", "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
         "grad": bool(t.requires_grad), "leaf": bool(t.is_leaf)}
    if t.numel():
        x = t.detach()
        if x.dtype == torch.bool or not x.is_floating_point():
            x = x.abs() if x.is_complex() else x
            x = x.to(torch.float32)
        ok = torch.isfinite(x)
        d["bad"] = int((~ok).sum())
        good = x[ok]
        if good.numel():
            d["min"], d["max"], d["mean"] = _num(good.min()), _num(good.max()), _num(good.mean())
            d["std"] = _num(good.std(unbiased=False))
        if preview:
            d["grid"] = grid(t)
    d["contig"] = bool(t.is_contiguous()) if t.dim() else True
    d["stride"] = list(t.stride()) if t.dim() else []
    if t.grad_fn is not None:
        d["fn"] = type(t.grad_fn).__name__
    return d


def module(m):
    rows = []
    for name, sub in m.named_modules():
        own = sum(p.numel() for p in sub.parameters(recurse=False))
        total = sum(p.numel() for p in sub.parameters())
        rows.append({"name": name or type(m).__name__, "type": type(sub).__name__,
                     "depth": 0 if not name else name.count(".") + 1, "own": own, "total": total,
                     "out": getattr(sub, "_lr_out", None)})
        if len(rows) > 160:
            break
    return {"kind": "module", "type": type(m).__name__, "rows": rows,
            "params": sum(p.numel() for p in m.parameters())}


def describe(v, preview=True):
    try:
        import torch
        import numpy as np
        if isinstance(v, torch.Tensor):
            return tensor(v, preview)
        if isinstance(v, torch.nn.Module):
            return module(v) if preview else {"kind": "value", "type": type(v).__name__, "s": type(v).__name__}
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiub":
            d = tensor(torch.from_numpy(np.array(v)), preview)
            d["kind"], d["dtype"] = "array", str(v.dtype)
            return d
    except ImportError:
        pass
    s = repr(v)
    d = {"kind": "value", "type": type(v).__name__, "s": s if len(s) <= 200 else s[:197] + "..."}
    if hasattr(v, "__len__"):
        try:
            d["len"] = len(v)
        except Exception:
            pass
    return d


SKIP = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)


def variables(ns, limit=60):
    out = []
    for k, v in list(ns.items()):
        if k.startswith("_") or isinstance(v, SKIP):
            continue
        try:
            d = describe(v)
        except Exception as e:  # a hostile __repr__ must not break the inspector
            d = {"kind": "value", "type": type(v).__name__, "s": "<%s>" % type(e).__name__}
        d["name"] = k
        out.append(d)
        if len(out) >= limit:
            break
    return out


def brief(v):
    """One-token summary for the line-by-line trace."""
    try:
        import torch
        import numpy as np
        if isinstance(v, torch.Tensor):
            if v.dim() == 0:
                return "%.4g" % v.item()
            return "(" + ", ".join(map(str, v.shape)) + (",)" if v.dim() == 1 else ")")
        if isinstance(v, np.ndarray):
            return "np(" + ", ".join(map(str, v.shape)) + ")"
    except Exception:
        return "?"
    if isinstance(v, float):
        return "%.5g" % v
    if isinstance(v, (int, bool, str, type(None))):
        s = repr(v)
        return s if len(s) < 40 else s[:37] + "..."
    if isinstance(v, (list, tuple, dict, set)):
        s = repr(v)
        return s if len(s) < 40 and "tensor" not in s else "%s of %d" % (type(v).__name__, len(v))
    return None
