"""Runs learner code, tests and traces. Every result is a JSON event passed to sink.emit(str)."""
import __future__
import io
import json
import os
import sys
import time
import traceback
import types

from . import checks, compat, inspectors

FLAGS = __future__.annotations.compiler_flag


class _Out(io.TextIOBase):
    def __init__(self, emit, kind, cap=200000):
        self.emit, self.kind, self.buf, self.left = emit, kind, "", cap
        self.last = time.time()

    def writable(self):
        return True

    def write(self, s):
        if self.left <= 0:
            return len(s)
        self.left -= len(s)
        self.buf += s
        if self.left <= 0:
            self.buf += "\n[output limit reached]\n"
        if len(self.buf) > 2000 or ("\n" in s and time.time() - self.last > 0.08):
            self.flush()
        return len(s)

    def flush(self):
        if self.buf:
            self.emit(json.dumps({"t": self.kind, "s": self.buf}))
            self.buf = ""
        self.last = time.time()


def warm(sink):
    t = time.time()
    import torch
    compat.install()
    try:
        # Measured inside the app: Android's PyTorch gains nothing from a second thread on large products and
        # loses a factor of 2 to 3 on the small networks of the lessons, because the threads mostly wait for
        # each other. Code that wants more threads can call torch.set_num_threads itself.
        torch.set_num_threads(1)
    except Exception:
        pass
    sink.emit(json.dumps({"t": "ready", "torch": torch.__version__, "python": sys.version.split()[0],
                          "ms": int((time.time() - t) * 1000)}))


def _frames(e, names):
    """Only the learner's own frames, innermost last."""
    out = []
    for f in traceback.extract_tb(e.__traceback__):
        if f.filename in names:
            out.append({"file": f.filename, "line": f.lineno, "fn": f.name})
    if isinstance(e, SyntaxError) and e.filename in names:
        out.append({"file": e.filename, "line": e.lineno or 1, "fn": ""})
    return out


ADVICE = {
    "shape": "Two axes that had to agree did not. Trace the code to see every shape, line by line.",
    "dtype": "The operation wants another number type. Class labels must be int64; most layers want float32.",
    "grad": "Autograd lost or rejected part of the graph. Look for .detach(), .item(), in-place edits or a second backward().",
    "view": "view() needs memory in order. After transpose or permute use reshape(), or contiguous().view().",
    "index": "An index points outside its axis.",
    "api": "A name or argument does not exist here. Check spelling and what the function returns.",
    "numerics": "A value left the range of floating point.",
}


def _error(e, names):
    tag = checks.classify(e)
    d = {"t": "error", "type": type(e).__name__, "msg": checks.message(e), "tag": tag,
         "frames": _frames(e, names), "advice": ADVICE.get(tag, "")}
    tb = e.__traceback__
    last = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename in names:
            last = tb.tb_frame
        tb = tb.tb_next
    if last is not None:
        loc = []
        for k, v in list(last.f_locals.items()):
            if k.startswith("_") or isinstance(v, inspectors.SKIP):
                continue
            b = inspectors.brief(v)
            if b is not None:
                loc.append([k, b])
        d["locals"] = loc[:24]
    return d


class _Session:
    """Temporarily installs sibling files as importable modules and captures output."""

    def __init__(self, emit, files):
        self.emit, self.files, self.names = emit, files, set(files)

    def __enter__(self):
        import lab
        self.lab = lab
        lab._emit = self.emit
        self.old = sys.stdout, sys.stderr
        self.out, self.err = _Out(self.emit, "out"), _Out(self.emit, "err")
        sys.stdout, sys.stderr = self.out, self.err
        self.finder = _Finder(self.files)
        sys.meta_path.insert(0, self.finder)
        for n in self.files:
            sys.modules.pop(n[:-3], None)
        return self

    def __exit__(self, *a):
        self.out.flush()
        self.err.flush()
        sys.stdout, sys.stderr = self.old
        sys.meta_path.remove(self.finder)
        for n in self.files:
            sys.modules.pop(n[:-3], None)
        self.lab._emit = None
        return False


class _Finder:
    def __init__(self, files):
        self.files = files

    def find_spec(self, name, path=None, target=None):
        f = name + ".py"
        if f in self.files:
            from importlib.machinery import ModuleSpec
            return ModuleSpec(name, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        f = module.__name__ + ".py"
        module.__file__ = f
        exec(compile(self.files[f], f, "exec", flags=FLAGS, dont_inherit=True), module.__dict__)


def _seed():
    import random
    import numpy as np
    import torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def run(sink, files_json, entry):
    """Run one file; siblings are importable."""
    import torch
    compat.install()
    files = json.loads(files_json)
    emit = sink.emit
    ns = {"__name__": "__main__", "__file__": entry}
    t0 = time.perf_counter()
    ok = True
    with _Session(emit, files) as s:
        torch.set_grad_enabled(True)
        _seed()
        try:
            exec(compile(files[entry], entry, "exec", flags=FLAGS, dont_inherit=True), ns)
        except SystemExit:
            pass
        except KeyboardInterrupt:
            raise
        except BaseException as e:
            ok = False
            s.out.flush()
            emit(json.dumps(_error(e, s.names)))
        ms = (time.perf_counter() - t0) * 1000
        s.out.flush()
        try:
            emit(json.dumps({"t": "vars", "v": inspectors.variables(ns)}))
        except Exception:
            pass
    emit(json.dumps({"t": "done", "ok": ok, "ms": ms}))


def test(sink, code, tests, solution):
    """Run test_* and hidden_* functions against the learner's code."""
    import torch
    compat.install()
    emit = sink.emit
    name = "answer.py"
    ns = {"__name__": "answer", "__file__": name}
    results = []
    t0 = time.perf_counter()
    with _Session(emit, {name: code}) as s:
        torch.set_grad_enabled(True)
        _seed()
        try:
            exec(compile(code, name, "exec", flags=FLAGS, dont_inherit=True), ns)
        except BaseException as e:
            s.out.flush()
            emit(json.dumps(_error(e, s.names)))
            emit(json.dumps({"t": "tests", "ok": False, "r": [], "ms": 0}))
            return
        tn = dict(ns)
        tn.update(checks.API)
        ref = types.SimpleNamespace()
        if solution:
            rn = {"__name__": "reference"}
            _seed()
            exec(compile(solution, "reference.py", "exec", flags=FLAGS, dont_inherit=True), rn)
            ref = types.SimpleNamespace(**{k: v for k, v in rn.items() if not k.startswith("__")})
        tn["ref"] = ref
        before = set(tn)
        exec(compile(tests, "tests.py", "exec", flags=FLAGS, dont_inherit=True), tn)
        for k in [k for k in tn if k not in before and (k.startswith("test_") or k.startswith("hidden_"))]:
            r = {"name": k.split("_", 1)[1].replace("_", " "), "hidden": k.startswith("hidden_"), "ok": True}
            _seed()
            torch.set_grad_enabled(True)
            t1 = time.perf_counter()
            try:
                tn[k]()
            except BaseException as e:
                r["ok"] = False
                r["tag"] = checks.classify(e)
                r["msg"] = checks.message(e) or type(e).__name__
                if not isinstance(e, checks.Check):
                    r["msg"] = "%s: %s" % (type(e).__name__, r["msg"])
                fr = _frames(e, {name})
                if fr:
                    r["line"] = fr[-1]["line"]
                if r["tag"] in ADVICE and not isinstance(e, checks.Check):
                    r["advice"] = ADVICE[r["tag"]]
            r["ms"] = (time.perf_counter() - t1) * 1000
            results.append(r)
    emit(json.dumps({"t": "tests", "ok": bool(results) and all(r["ok"] for r in results), "r": results,
                     "ms": (time.perf_counter() - t0) * 1000}))


def trace(sink, code, limit=600):
    """Execute while recording, for every line, which variables changed and what they became."""
    import torch
    compat.install()
    emit = sink.emit
    name = "main.py"
    steps = []
    prev = {}

    class Stop(Exception):
        pass

    def snap(frame):
        cur = {}
        for k, v in list(frame.f_locals.items()):
            if k.startswith("_") or isinstance(v, inspectors.SKIP) or k in ("self",):
                continue
            b = inspectors.brief(v)
            if b is not None:
                cur[k] = b
        return cur

    pending = {}

    def flush(frame):
        i = pending.pop(id(frame), None)
        if i is None:
            return
        cur = snap(frame)
        old = prev.get(id(frame), {})
        steps[i]["c"] = [[k, v] for k, v in cur.items() if old.get(k) != v]
        prev[id(frame)] = cur

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != name:
            return None
        if event == "call":
            prev[id(frame)] = {}
            args = snap(frame)
            if frame.f_code.co_name != "<module>":
                steps.append({"l": frame.f_lineno, "f": frame.f_code.co_name, "c": [[k, v] for k, v in args.items()], "e": "call"})
                prev[id(frame)] = args
        elif event == "line":
            flush(frame)
            if len(steps) >= limit:
                raise Stop()
            pending[id(frame)] = len(steps)
            steps.append({"l": frame.f_lineno, "f": frame.f_code.co_name, "c": []})
        elif event == "return":
            flush(frame)
            if frame.f_code.co_name != "<module>":
                b = inspectors.brief(arg)
                steps.append({"l": frame.f_lineno, "f": frame.f_code.co_name, "c": [["return", b]] if b else [], "e": "ret"})
            prev.pop(id(frame), None)
        return tracer

    ns = {"__name__": "__main__", "__file__": name}
    cut = False
    with _Session(emit, {name: code}) as s:
        _seed()
        torch.set_grad_enabled(True)
        try:
            c = compile(code, name, "exec", flags=FLAGS, dont_inherit=True)
            sys.settrace(tracer)
            try:
                exec(c, ns)
            finally:
                sys.settrace(None)
        except Stop:
            cut = True
        except SystemExit:
            pass
        except BaseException as e:
            s.out.flush()
            emit(json.dumps(_error(e, s.names)))
    emit(json.dumps({"t": "trace", "steps": steps, "cut": cut}))
    emit(json.dumps({"t": "done", "ok": True, "ms": 0}))
