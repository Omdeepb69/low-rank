"""Test helpers that say *how* an answer is wrong, not only that it is."""
import re


class Check(AssertionError):
    def __init__(self, tag, msg):
        super().__init__(msg)
        self.tag = tag


def _t(x):
    import numpy as np
    import torch
    if isinstance(x, torch.Tensor):
        return x.detach()
    if isinstance(x, np.ndarray):
        return torch.from_numpy(np.array(x))
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], torch.Tensor):
        return torch.stack([a.detach() for a in x])
    return torch.as_tensor(x)


def _s(shape):
    return "(" + ", ".join(map(str, shape)) + (",)" if len(shape) == 1 else ")")


def shape(x, want, msg=""):
    lead = msg + ": " if msg else ""
    if x is None:
        raise Check("api", lead + "got None. Is there a return statement?")
    if not hasattr(x, "shape"):
        raise Check("api", lead + "expected a tensor, got %s." % type(x).__name__)
    if tuple(x.shape) != tuple(want):
        raise Check("shape", lead + "expected shape %s, got %s." % (_s(want), _s(x.shape)))


def _diagnose(a, b):
    """a: learner, b: reference; same shape, finite, but different."""
    import torch
    a, b = a.double(), b.double()
    n = a.numel()

    def near(p, q):
        return torch.allclose(p, q, rtol=1e-3, atol=1e-5)
    if near(-a, b):
        return "sign", "Every value has the right size and the wrong sign."
    if n > 1:
        big = b.abs() > 1e-6
        if big.any() and near(a[~big], b[~big]):
            r = a[big] / b[big]
            if (r - r.mean()).abs().max() < 1e-3 * r.mean().abs().clamp_min(1e-9):
                k = r.mean().item()
                return "math", "Every value is off by the same factor, %.4g. Look for a missing or extra scale (a mean instead of a sum, a forgotten 2, a square root)." % k
        d = a - b
        if (d - d.mean()).abs().max() < 1e-4 * (1 + d.mean().abs()):
            return "math", "Every value is off by the same constant, %.4g." % d.mean().item()
        if near(a.reshape(-1).sort()[0], b.reshape(-1).sort()[0]):
            return "index", "The values are right but in the wrong places. Check axis order, indexing or a reshape that should be a transpose."
        wrong = ~torch.isclose(a, b, rtol=1e-3, atol=1e-5)
        k = int(wrong.sum())
        if k < n:
            at = wrong.nonzero()[0].tolist()
            return "logic", "%d of %d values differ. First at index %s: expected %.5g, got %.5g." % (
                k, n, at, b[tuple(at)].item(), a[tuple(at)].item())
    i = (a - b).abs().reshape(-1).argmax()
    return "logic", "Expected %.5g, got %.5g%s." % (
        b.reshape(-1)[i].item(), a.reshape(-1)[i].item(), " at the worst entry" if n > 1 else "")


def close(got, want, tol=1e-4, msg=""):
    import torch
    lead = msg + ": " if msg else ""
    if got is None:
        raise Check("api", lead + "got None. Is there a return statement?")
    try:
        a = _t(got)
    except Exception:
        raise Check("api", lead + "expected a number or tensor, got %s." % type(got).__name__)
    b = _t(want)
    if a.is_complex() or b.is_complex():
        a, b = torch.view_as_real(a.to(torch.complex128)), torch.view_as_real(b.to(torch.complex128))
    if tuple(a.shape) != tuple(b.shape):
        extra = ""
        if a.dim() >= 2 and tuple(a.transpose(-1, -2).shape) == tuple(b.shape):
            extra = " It looks transposed."
        elif a.numel() == b.numel():
            extra = " The number of values is right, so check squeeze, keepdim or a reshape."
        raise Check("shape", lead + "expected shape %s, got %s.%s" % (_s(b.shape), _s(a.shape), extra))
    a, b = a.double(), b.double()
    if a.numel() == 0:
        return
    bad = ~torch.isfinite(a) & torch.isfinite(b)
    if bad.any():
        raise Check("numerics", lead + "%d of %d values are nan or inf. Something overflowed, or a zero reached a log or a division." % (int(bad.sum()), a.numel()))
    fin = torch.isfinite(b)
    if not torch.equal(a[~fin], b[~fin]) and not (torch.isnan(b[~fin]).all() and torch.isnan(a[~fin]).all()):
        raise Check("numerics", lead + "expected inf or nan entries in different places.")
    a, b = a[fin], b[fin]
    if a.numel() and (a - b).abs().max().item() > tol * max(1.0, b.abs().max().item()):
        full_a, full_b = _t(got), _t(want)
        if a.dim() == 2 and a.shape[0] == a.shape[1] and torch.allclose(a.t(), b, atol=1e-5):
            raise Check("shape", lead + "This is the transpose of the expected answer.")
        if fin.all() and not full_a.is_complex():
            tag, why = _diagnose(full_a.double(), full_b.double())
        else:
            tag, why = _diagnose(a, b)
        raise Check(tag, lead + why)


def eq(got, want, msg=""):
    import torch
    lead = msg + ": " if msg else ""
    if isinstance(got, torch.Tensor) and isinstance(want, torch.Tensor):
        return close(got, want, 1e-9, msg)
    if isinstance(got, torch.Tensor) and got.numel() == 1:
        got = got.item()
    if got is None and want is not None:
        raise Check("api", lead + "got None. Is there a return statement?")
    if got != want:
        raise Check("logic", lead + "expected %r, got %r." % (want, got))


def true(cond, msg, tag="logic"):
    if not bool(cond):
        raise Check(tag, msg)


def raises(fn, exc=Exception, msg=""):
    try:
        fn()
    except exc:
        return
    raise Check("logic", msg or "expected a %s to be raised." % exc.__name__)


def ops(fn):
    """How many torch operations fn dispatches. Loops over elements show up immediately."""
    import torch
    with torch.autograd.profiler.profile() as p:
        fn()
    return len(p.function_events)


RULES = [
    ("numerics", r"nan|inf\b|overflow|math domain|divide by zero|division by zero|singular"),
    ("grad", r"does not require grad|backward through the graph|modified by an inplace|leaf variable|grad can be implicitly|element \d+ of tensors|unused in the graph|leaf Variable"),
    ("dtype", r"expected scalar type|expected dtype|dtype|Expected object of|can't convert|not implemented for|must be Long|result type"),
    ("view", r"view size is not compatible|not contiguous"),
    ("shape", r"mat1|size mismatch|must match|shape|dimension|The size of tensor|invalid for input|batch1|batch2|expected \d+D|stack expects|Sizes of tensors|broadcast|size of tensor"),
    ("index", r"out of (range|bounds)|index"),
    ("api", r"has no attribute|unexpected keyword|positional argument|is not defined|No module named|not callable|NoneType"),
]


def message(e):
    """The text of an error. Android's PyTorch appends its C++ call stack, which helps nobody here."""
    return re.split(r"\s*Exception raised from ", str(e))[0]


def classify(e):
    if isinstance(e, Check):
        return e.tag
    if isinstance(e, SyntaxError):
        return "syntax"
    if isinstance(e, NotImplementedError):
        return "todo"
    if isinstance(e, (NameError, AttributeError)):
        return "api"
    if isinstance(e, IndexError) and "broadcast" not in str(e):
        return "index"  # the message talks about dimensions, but the mistake is the index
    s = message(e)
    for tag, pat in RULES:
        if re.search(pat, s, re.I):
            return tag
    return "logic"


API = {"shape": shape, "close": close, "eq": eq, "true": true, "raises": raises, "ops": ops}
