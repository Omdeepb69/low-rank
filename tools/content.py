#!/usr/bin/env python3
"""Low Rank content compiler and checker.

  tools/content.py check [path-or-id ...]   run every rule and every line of code (results are cached)
  tools/content.py build                    check everything, then write app/src/main/assets/content
  tools/content.py show [id ...]            print the recorded output of every code block
  tools/content.py report                   write docs/COVERAGE.md

Run it with tools/.venv38/bin/python: that environment holds the same Python 3.8 and torch 1.8.1
that ship inside the app.
"""
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "app/src/main/python")
sys.path.insert(0, ENGINE)
CONTENT = os.path.join(ROOT, "content")
OUT = os.path.join(ROOT, "app/src/main/assets/content")
CACHE = os.path.join(ROOT, "tools/.cache")

LABS = """matmul broadcast strides autograd gradflow activations losses optimizers playground conv receptive
embedding attention block positions bpe kvcache diffusion latent lowrank quant floats memory roofline
parallel sampling schedule normaxis gates gan graph gridworld""".split()
STAGES = "predict complete component scratch torch debug optimize combine blind".split()
TAGS = """shape view index dtype numerics sign grad api logic math concept init mask perf leak""".split()
FACETS = "explain derive build fix".split()
GROUPS = ["Tensors", "Layers", "Activations", "Losses", "Optimisers", "Normalisation", "Training", "Evaluation",
          "Checkpointing", "Vision", "Attention", "Transformers", "Positions", "Tokenisers", "Language models",
          "Generative", "Multimodal", "Fine-tuning", "Quantisation", "Precision", "Distributed", "Inference", "Profiling",
          "Data", "Research"]


class Bad(Exception):
    pass


# ---------------------------------------------------------------- parsing

def split_items(path):
    items, cur = [], None
    for n, line in enumerate(open(path, encoding="utf-8").read().split("\n"), 1):
        m = re.match(r"^=== (\w+) ([\w.\-]+)\s*$", line)
        if m:
            cur = {"kind": m.group(1), "id": m.group(2), "file": os.path.relpath(path, ROOT), "at": n, "lines": []}
            items.append(cur)
        elif cur is not None:
            cur["lines"].append(line)
        elif line.strip() and not line.startswith("#"):
            raise Bad("%s:%d: text before the first === line" % (path, n))
    for it in items:
        it["raw"] = "\n".join(it["lines"])
        head, i = {}, 0
        L = it["lines"]
        while i < len(L) and L[i].strip():
            if L[i].startswith("--- ") or it["kind"] == "cards":
                break
            k, _, v = L[i].partition(":")
            head[k.strip()] = v.strip()
            i += 1
        it["head"] = head
        secs, sec = [], None
        for l in L[i:]:
            m = re.match(r"^--- (\w+)(.*)$", l)
            if m and it["kind"] != "cards":
                attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(2)))
                rest = re.sub(r'(\w+)="([^"]*)"', "", m.group(2)).strip()
                sec = {"name": m.group(1), "arg": rest, "attrs": attrs, "body": []}
                secs.append(sec)
            elif sec is not None:
                sec["body"].append(l)
            elif l.strip() and it["kind"] != "cards":
                raise Bad("%s %s: stray text %r" % (it["kind"], it["id"], l[:50]))
        for s in secs:
            s["body"] = "\n".join(s["body"]).strip("\n")
        it["secs"] = secs
        del it["lines"]
    return items


def words(s):
    return [w.strip() for w in re.split(r"[,\s]+", s or "") if w.strip()]


def fields(body, keys):
    """Leading `key: value` lines; returns (dict, rest)."""
    d, L = {}, body.split("\n")
    i = 0
    while i < len(L):
        m = re.match(r"^(\w+):\s?(.*)$", L[i])
        if m and m.group(1) in keys:
            k, v = m.group(1), [m.group(2)]
            i += 1
            while i < len(L) and L[i].startswith("  ") and L[i].strip():
                v.append(L[i].strip())
                i += 1
            d[k] = " ".join(v).strip()
        else:
            break
    return d, "\n".join(L[i:]).strip("\n")


def bullets(body):
    out = []
    for l in body.split("\n"):
        if l.startswith("- "):
            out.append(l[2:].rstrip())
        elif out and l.strip():
            out[-1] += " " + l.strip() if not l.startswith("    ") else "\n" + l[4:]
    return out


def prose(s, where, limit=None):
    if "\u2014" in s:
        raise Bad(where + ": no em dashes, use a comma, a colon or a full stop")
    t = re.sub(r"```.*?```", "", s, flags=re.S)
    t = re.sub(r"`[^`]*`", "", t)
    if t.replace("\\$", "").count("$") % 2:
        raise Bad(where + ": unbalanced $ in %r" % s[:70])
    if limit and len(t.split()) > limit:
        raise Bad(where + ": %d words, the limit is %d. Split it with something the learner does." % (len(t.split()), limit))
    return s.strip()


# ---------------------------------------------------------------- blocks

BLANK = re.compile(r"\[\[(.+?)\]\]")


def block(s, where):
    n, b, a = s["name"], s["body"], s["attrs"]
    d = {"k": n}
    if a.get("node"):
        d["node"] = a["node"]
    if n == "text":
        d["md"] = prose(b, where, 130)
    elif n == "predict":
        f, rest = fields(b, ("q",))
        if "```" in rest.split("\n- ")[0]:
            pre = rest[: rest.index("\n- [")]
            f["q"] = f.get("q", "") + "\n\n" + pre.strip()
            rest = rest[rest.index("\n- [") + 1:]
        d["q"] = prose(f.get("q", ""), where)
        opts = []
        for l in bullets(rest):
            m = re.match(r"^\[(x| )\]\s*(.*?)\s*::\s*(.*?)(?:\s*\|\s*(\w+))?$", l, re.S)
            if not m:
                raise Bad(where + ": option must look like `- [x] text :: feedback | tag`, got %r" % l[:60])
            if m.group(4) and m.group(4) not in TAGS:
                raise Bad(where + ": unknown tag " + m.group(4))
            opts.append({"ok": m.group(1) == "x", "t": prose(m.group(2), where), "why": prose(m.group(3), where), "tag": m.group(4) or "concept"})
        if len(opts) < 2 or not any(o["ok"] for o in opts) or all(o["ok"] for o in opts) or not d["q"]:
            raise Bad(where + ": predict needs q:, at least two options, some right and some wrong")
        d["opts"] = opts
    elif n == "number":
        f, rest = fields(b, ("q", "answer", "tol", "unit", "why"))
        d.update(q=prose(f["q"], where), answer=float(eval(f["answer"], {})), tol=float(f.get("tol", 0) or 0), unit=f.get("unit", ""), why=prose(f["why"], where))
    elif n == "code":
        d.update(title=a.get("title", ""), src=b, slow=a.get("run") == "no")
    elif n == "fill":
        f, rest = fields(b, ("q", "why"))
        blanks = [[x.strip() for x in m.split("||")] for m in BLANK.findall(rest)]
        if not blanks:
            raise Bad(where + ": fill has no [[blank]]")
        d.update(q=prose(f["q"], where), why=prose(f.get("why", ""), where), blanks=blanks, src=BLANK.sub("\u0001", rest))
        d["_run"] = BLANK.sub(lambda m: m.group(1).split("||")[0].strip(), rest)
    elif n == "parsons":
        f, rest = fields(b, ("q", "why"))
        L = [l for l in rest.split("\n") if l.strip()]
        d.update(q=prose(f["q"], where), why=prose(f.get("why", ""), where),
                 lines=[l for l in L if not l.startswith("#x ")], extra=[l[3:] for l in L if l.startswith("#x ")])
        if not 3 <= len(d["lines"]) <= 14:
            raise Bad(where + ": parsons wants 3 to 14 lines")
    elif n == "shapes":
        f, rest = fields(b, ("q", "why"))
        rows, setup = [], []
        for l in rest.split("\n"):
            if " -> " in l:
                src, dims = l.rsplit(" -> ", 1)
                rows.append({"src": src.rstrip(), "dims": [int(x) for x in re.findall(r"\d+", dims)]})
            elif l.strip():
                if rows:
                    raise Bad(where + ": setup lines come before the first ->")
                setup.append(l)
        if not rows:
            raise Bad(where + ": shapes needs `expr -> 2, 3` rows")
        d.update(q=prose(f.get("q", "Give the shape after each line."), where), why=prose(f.get("why", ""), where), setup="\n".join(setup), rows=rows)
    elif n == "bug":
        f, rest = fields(b, ("q", "why", "fix", "tag"))
        L = rest.split("\n")
        at = [i for i, l in enumerate(L) if l.rstrip().endswith("#!")]
        if len(at) != 1 or "fix" not in f or "why" not in f:
            raise Bad(where + ": bug needs exactly one line ending in #!, plus fix: and why:")
        L[at[0]] = re.sub(r"\s*#!\s*$", "", L[at[0]])
        ind = re.match(r"\s*", L[at[0]]).group(0)
        d.update(q=prose(f["q"], where), why=prose(f["why"], where), fix=f["fix"], src="\n".join(L), line=at[0], tag=f.get("tag", "logic"))
        if d["tag"] not in TAGS:
            raise Bad(where + ": unknown tag " + d["tag"])
        L2 = list(L)
        L2[at[0]] = ind + f["fix"]
        d["_run"] = "\n".join(L2)
    elif n == "lab":
        d.update(id=s["arg"], mission=prose(b, where, 90))
        if s["arg"] not in LABS:
            raise Bad(where + ": unknown lab %r" % s["arg"])
    elif n == "reflect":
        f, rest = fields(b, ("q", "model"))
        d.update(q=prose(f["q"], where), model=prose(f["model"], where))
    elif n == "compare":
        rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in b.split("\n") if l.strip().startswith("|")]
        rows = [r for r in rows if not all(re.match(r"^:?-+:?$", c) for c in r)]
        if len(rows) < 2 or len(set(map(len, rows))) != 1 or len(rows[0]) > 4:
            raise Bad(where + ": compare needs a table with a header, equal rows and at most 4 columns")
        prose(b, where)
        d.update(head=rows[0], rows=rows[1:])
    elif n == "problem":
        d["id"] = s["arg"]
    else:
        raise Bad(where + ": unknown block --- " + n)
    return d


# ---------------------------------------------------------------- items

def load(paths=None):
    ideas, lands, nodes = [], [], []
    for l in open(os.path.join(CONTENT, "graph.txt"), encoding="utf-8"):
        l = l.rstrip("\n")
        if not l.strip() or l.startswith("#"):
            continue
        kind, rest = l.split(" ", 1)
        p = [x.strip() for x in rest.split("|")]
        if kind == "idea":
            ideas.append({"id": p[0], "tex": p[1], "name": p[2], "claim": p[3]})
        elif kind == "land":
            lands.append({"id": p[0], "name": p[1], "about": p[2]})
        elif kind == "node":
            nodes.append({"id": p[0], "title": p[1], "gloss": p[2], "needs": words(p[3])})
    ids = {n["id"] for n in nodes}
    for n in nodes:
        i, _, t = n["id"].partition(".")
        assert i in {x["id"] for x in ideas} and t in {x["id"] for x in lands}, n["id"]
        for r in n["needs"]:
            assert r in ids, "%s needs unknown %s" % (n["id"], r)
    state = {}

    def visit(i):
        if state.get(i) == 1:
            raise Bad("prerequisite cycle through " + i)
        if state.get(i) == 2:
            return
        state[i] = 1
        for r in next(n for n in nodes if n["id"] == i)["needs"]:
            visit(r)
        state[i] = 2
    for n in nodes:
        visit(n["id"])
    items, errors = [], []
    for path in sorted(glob.glob(os.path.join(CONTENT, "*", "*.md"))):
        try:
            raw = split_items(path)
        except Bad as e:
            errors.append(str(e))
            continue
        for it in raw:
            try:
                items.append(compile_item(it, ids))
            except (Bad, KeyError, ValueError, SyntaxError, StopIteration) as e:
                errors.append("%s:%d %s %s: %s%s" % (it["file"], it["at"], it["kind"], it["id"], "missing " if isinstance(e, KeyError) else "", e))
    seen = {}
    for it in items:
        k = (it["kind"], it["id"])
        if k in seen:
            errors.append("%s: duplicate %s %s (also in %s)" % (it["file"], k[0], k[1], seen[k]))
        seen[k] = it["file"]
    probs = {i["id"] for i in items if i["kind"] == "problem"}
    for it in items:
        for b in it["data"].get("blocks", []):
            if b["k"] == "problem" and b["id"] not in probs:
                errors.append("%s: %s refers to missing problem %s" % (it["file"], it["id"], b["id"]))
    return {"ideas": ideas, "lands": lands, "nodes": nodes}, items, errors


def need_node(n, ids):
    if n not in ids:
        raise Bad("unknown node %r" % n)
    return n


def compile_item(it, ids):
    h, kind, i = it["head"], it["kind"], it["id"]
    secs = {}
    for s in it["secs"]:
        secs.setdefault(s["name"], []).append(s)
    one = lambda n: secs[n][0]["body"]
    opt = lambda n: secs[n][0]["body"] if n in secs else ""
    d = {"id": i}
    if kind in ("session", "paper"):
        d.update(title=h["title"], teaches=[need_node(n, ids) for n in words(h["teaches"])], minutes=int(h["minutes"]), hook=prose(h["hook"], i, 45), kind=kind)
        if kind == "paper":
            d.update(authors=h["authors"], year=int(h["year"]), url=h["url"])
        d["blocks"] = [block(s, "%s block %d (%s)" % (i, k + 1, s["name"])) for k, s in enumerate(it["secs"])]
        run = 0
        for k, b in enumerate(d["blocks"]):
            if b.get("node"):
                need_node(b["node"], ids)
            run = run + 1 if b["k"] in ("text", "compare") else 0
            if run > 2:
                raise Bad("block %d: three passive blocks in a row. Make the learner do something." % (k + 1))
        act = sum(b["k"] not in ("text", "compare") for b in d["blocks"])
        if act * 2 < len(d["blocks"]):
            raise Bad("only %d of %d blocks are active" % (act, len(d["blocks"])))
        if not any(b["k"] in ("predict", "number", "reflect", "shapes") for b in d["blocks"]):
            raise Bad("no retrieval or prediction in this session")
    elif kind == "problem":
        c, _, k = h["load"].partition("/")
        d.update(title=h["title"], node=need_node(h["node"], ids), also=[need_node(n, ids) for n in words(h.get("also"))], stage=h["stage"],
                 concept=int(c), code=int(k), minutes=int(h["minutes"]), tags=words(h["tags"]), paper=h.get("paper", ""))
        if d["stage"] not in STAGES:
            raise Bad("stage must be one of " + " ".join(STAGES))
        for t in d["tags"]:
            if t not in TAGS:
                raise Bad("unknown tag " + t)
        if not (1 <= d["concept"] <= 5 and 1 <= d["code"] <= 5):
            raise Bad("load is concept/code, each 1 to 5")
        d.update(brief=prose(one("brief"), i, 220), goals=bullets(one("goals")), starter=one("starter"), tests=one("tests"), solution=one("solution"),
                 hints=[prose(x, i) for x in bullets(one("hints"))], why=prose(one("why"), i), walkthrough=prose(one("walkthrough"), i),
                 mistakes=[prose(x, i) for x in bullets(one("mistakes"))], faster=prose(opt("faster"), i), further=[prose(x, i) for x in bullets(opt("further"))])
        d["wrong"] = [{"tag": s["arg"], "src": s["body"]} for s in secs.get("wrong", [])]
        if len(d["hints"]) < 2:
            raise Bad("give at least two progressive hints")
        if not d["mistakes"] or not d["goals"]:
            raise Bad("goals and mistakes must be bullet lists")
        if len(re.findall(r"^def (?:test|hidden)_\w+", d["tests"], re.M)) < 2:
            raise Bad("at least two test functions")
    elif kind == "template":
        d.update(title=h["title"], group=h["group"], node=need_node(h["node"], ids), runs=h.get("runs", "yes") == "yes", needs=h.get("needs", ""))
        if d["group"] not in GROUPS:
            raise Bad("group must be one of " + ", ".join(GROUPS))
        d.update(code=one("code"), use=opt("use"))
        for k in ("what", "why", "how", "when", "performance", "alternatives"):
            d[k] = prose(one(k), i, 110)
        d["params"] = bullets(opt("params"))
        d["mistakes"] = [prose(x, i) for x in bullets(one("mistakes"))]
        if not d["runs"] and not d["needs"]:
            raise Bad("runs: no must say what it needs, for example `needs: a CUDA GPU`")
    elif kind == "cards":
        need_node(i, ids)
        cards, cur = [], None
        for l in it["raw"].split("\n"):
            m = re.match(r"^\? \[(\w+)\] (.*)$", l)
            if m:
                if m.group(1) not in FACETS:
                    raise Bad("facet must be one of " + " ".join(FACETS))
                cur = {"facet": m.group(1), "q": m.group(2), "a": "", "right": "", "wrong": []}
                cards.append(cur)
            elif l.startswith("= ") and cur:
                cur["a"] = l[2:]
            elif l.startswith("+ ") and cur:
                cur["right"] = l[2:]
            elif l.startswith("- ") and cur:
                cur["wrong"].append(l[2:])
            elif l.strip() and cur:
                k = "a" if cur["a"] else "q"
                cur[k] += "\n" + l
        for n, c in enumerate(cards):
            prose(c["q"], i, 60), prose(c["a"], i, 80)
            if not c["a"]:
                raise Bad("card without an answer: " + c["q"][:50])
            opts = [c["right"]] + c["wrong"]
            if len(opts) != 3 or not all(opts) or len(set(opts)) != 3:
                raise Bad("a card needs one `+ ` line and two different `- ` lines: " + c["q"][:50])
            for o in opts:
                prose(o, i, 20)
            c["id"] = "%s#%s" % (i, hashlib.md5(c["q"].encode()).hexdigest()[:6])
        if not cards:
            raise Bad("no cards")
        d["cards"] = cards
    else:
        raise Bad("unknown kind " + kind)
    return {"kind": kind, "id": i, "file": it["file"], "at": it["at"], "raw": it["raw"], "data": d}


# ---------------------------------------------------------------- execution

WORKERS = 3
# The rule for authors is 8 s for one run alone. With three processes on the cores, the same runs were measured 1.6 times slower.
LIMIT = 8 * 1.6


class Sink:
    def __init__(self):
        self.ev = []

    def emit(self, s):
        self.ev.append(json.loads(s))

    def text(self):
        return "".join(e["s"] for e in self.ev if e["t"] == "out")

    def error(self):
        for e in self.ev:
            if e["t"] == "error":
                at = e["frames"][-1]["line"] if e["frames"] else "?"
                return "%s line %s: %s" % (e["type"], at, e["msg"][:300])
        return None


def execute(src):
    from lowrank import runner
    s = Sink()
    runner.run(s, json.dumps({"main.py": src}), "main.py")
    return s


def tests(code, d):
    from lowrank import runner
    s = Sink()
    runner.test(s, code, d["tests"], d["solution"])
    r = [e for e in s.ev if e["t"] == "tests"][0]
    return r, s.error()


def check_item(it):
    """Returns recorded outputs to merge into the bundle. Raises Bad."""
    d, k, rec = it["data"], it["kind"], {}
    if k in ("session", "paper"):
        for n, b in enumerate(d["blocks"]):
            w = "block %d (%s)" % (n + 1, b["k"])
            if b["k"] == "code" and not b["slow"]:
                t = time.time()
                s = execute(b["src"])
                if s.error():
                    raise Bad("%s: %s" % (w, s.error()))
                if not s.text().strip() and not any(e["t"] in ("plot", "show", "profile") for e in s.ev):
                    raise Bad(w + ": prints and plots nothing")
                if time.time() - t > LIMIT:
                    raise Bad("%s: takes %.0f s here; keep it under 8 s, phones are slower" % (w, time.time() - t))
                rec[str(n)] = s.text()[:1500]
            elif b["k"] in ("fill", "bug"):
                e = execute(b["_run"]).error()
                if e:
                    raise Bad("%s: the correct version fails: %s" % (w, e))
            elif b["k"] == "parsons":
                e = execute("\n".join(b["lines"])).error()
                if e:
                    raise Bad("%s: the correct order fails: %s" % (w, e))
            elif b["k"] == "shapes":
                src = "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n" + b["setup"] + "\n"
                for j, r in enumerate(b["rows"]):
                    m = re.match(r"^(\w+)\s*=[^=]", r["src"])
                    src += (r["src"] + "\n_r = " + m.group(1) if m else "_r = " + r["src"]) + "\nprint(list(_r.shape))\n"
                s = execute(src)
                if s.error():
                    raise Bad("%s: %s" % (w, s.error()))
                got = [json.loads(x) for x in s.text().strip().split("\n")]
                for r, g in zip(b["rows"], got):
                    if r["dims"] != g:
                        raise Bad("%s: `%s` has shape %s, not %s" % (w, r["src"], g, r["dims"]))
    elif k == "problem":
        t = time.time()
        r, e = tests(d["solution"], d)
        if e or not r["ok"]:
            bad = [x for x in r["r"] if not x["ok"]]
            raise Bad("reference solution fails: %s" % (e or "; ".join("%s: %s" % (x["name"], x["msg"][:200]) for x in bad)))
        if time.time() - t > LIMIT:
            raise Bad("tests take %.0f s; keep them under 8 s" % (time.time() - t))
        r, e = tests(d["starter"], d)
        if r["ok"]:
            raise Bad("the starter code already passes")
        if e and "SyntaxError" in e:
            raise Bad("starter does not parse: " + e)
        for n, wv in enumerate(d["wrong"]):
            r, e = tests(wv["src"], d)
            if r["ok"]:
                raise Bad("wrong variant %d passes every test" % (n + 1))
            tags = {x.get("tag") for x in r["r"] if not x["ok"]}
            if wv["tag"] and not e and wv["tag"] not in tags:
                raise Bad("wrong variant %d is diagnosed as %s, expected %s" % (n + 1, sorted(tags), wv["tag"]))
    elif k == "template" and d["runs"]:
        s = execute(d["code"] + "\n\n" + d["use"])
        if s.error():
            raise Bad("template fails: " + s.error())
        rec["use"] = s.text()[:1200]
    elif k == "template":
        compile(d["code"] + "\n\n" + d["use"], it["id"], "exec")
    return rec


def engine_hash():
    h = hashlib.md5()
    for p in sorted(glob.glob(ENGINE + "/**/*.py", recursive=True)):
        h.update(open(p, "rb").read())
    h.update(open(__file__, "rb").read())
    return h.hexdigest()


def run_checks(items, only=None, budget=None):
    """Executes items whose source changed, in a few processes. The lock keeps parallel authors from fighting for RAM."""
    os.makedirs(CACHE, exist_ok=True)
    eh = engine_hash()
    errors, rec, todo = [], {}, []
    for it in items:
        if it["kind"] == "cards":
            continue
        key = hashlib.md5((eh + it["kind"] + it["id"] + it["raw"]).encode()).hexdigest()
        p = os.path.join(CACHE, key + ".json")
        if os.path.exists(p):
            rec[(it["kind"], it["id"])] = json.load(open(p))
        elif only is None or it["id"] in only or any(it["file"].endswith(o) or o.endswith(it["file"]) for o in only):
            todo.append((it, p))
    if not todo:
        return errors, rec, 0
    with open(os.path.join(CACHE, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Fresh processes, not forks: a fork inherits a dead thread pool and hangs in the first tensor operation.
        kids, n = [], min(WORKERS, len(todo))
        for w in range(n):
            job, out = (os.path.join(CACHE, "worker%d.%s" % (w, x)) for x in ("in", "out"))
            with open(job, "w") as f:
                json.dump([todo[w::n], budget], f)
            kids.append((subprocess.Popen([sys.executable, os.path.abspath(__file__), "_work", job, out]), job, out))
        done = 0
        for proc, job, out in kids:
            status = proc.wait()
            os.remove(job)
            if status:
                errors.append("a checking process ended with status %d; run the same command again" % status)
                continue
            r = json.load(open(out))
            os.remove(out)
            errors += r["errors"]
            done += r["done"]
        for it, p in todo:
            if os.path.exists(p):
                rec[(it["kind"], it["id"])] = json.load(open(p))
        left = sum(not os.path.exists(p) for _, p in todo) - (done - sum(os.path.exists(p) for _, p in todo))
        if left > 0:
            errors.append("stopped after %d s with %d items unchecked; run the same command again" % (budget or 0, left))
    return errors, rec, done




def work(todo, budget):
    """One checking process. An item that passes is remembered on disk until it or the engine changes."""
    import torch
    from lowrank import runner
    runner.warm(Sink())
    torch.set_num_threads(1)
    start = time.time()

    class Slow(Exception):
        pass

    def alarm(*_):
        raise Slow("took more than 30 s")
    signal.signal(signal.SIGALRM, alarm)
    errors, done = [], 0
    for it, p in todo:
        if budget and time.time() - start > budget:
            break
        signal.alarm(30)
        t = time.time()
        try:
            r = check_item(it)
            json.dump(r, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
        except (Bad, Slow) as e:
            errors.append("%s:%d %s %s: %s" % (it["file"], it["at"], it["kind"], it["id"], e))
        finally:
            signal.alarm(0)
        done += 1
        if time.time() - t > 4:
            print("  slow: %s %s %.1f s" % (it["kind"], it["id"], time.time() - t))
    return {"errors": errors, "done": done}


# ---------------------------------------------------------------- bundle

def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def build(graph, items, rec):
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    core = dict(graph, version=1, sessions=[], problems=[], templates=[], cards=[])
    for it in items:
        d, k = dict(it["data"]), it["kind"]
        r = rec.get((k, it["id"]), {})
        if k in ("session", "paper"):
            for n, b in enumerate(d["blocks"]):
                b.pop("_run", None)
                if str(n) in r:
                    b["out"] = r[str(n)]
            meta = {x: d[x] for x in ("id", "title", "teaches", "minutes", "hook", "kind", "authors", "year", "url") if x in d}
            meta["blocks"] = len(d["blocks"])
            meta["labs"] = [b["id"] for b in d["blocks"] if b["k"] == "lab"]
            meta["problems"] = [b["id"] for b in d["blocks"] if b["k"] == "problem"]
            core["sessions"].append(meta)
            write("%s/session/%s.json" % (OUT, it["id"]), d)
        elif k == "problem":
            d.pop("wrong")
            core["problems"].append({x: d[x] for x in ("id", "title", "node", "also", "stage", "concept", "code", "minutes", "tags", "paper")})
            write("%s/problem/%s.json" % (OUT, it["id"]), d)
        elif k == "template":
            d["out"] = r.get("use", "")
            core["templates"].append({x: d[x] for x in ("id", "title", "group", "node", "runs", "what")})
            write("%s/template/%s.json" % (OUT, it["id"]), d)
        elif k == "cards":
            core["cards"] += [dict(c, node=it["id"]) for c in d["cards"]]
    order = {n["id"]: i for i, n in enumerate(graph["nodes"])}
    stage = {s: i for i, s in enumerate(STAGES)}
    core["problems"].sort(key=lambda p: (order[p["node"]], p["concept"] + p["code"], stage[p["stage"]]))
    core["sessions"].sort(key=lambda s: (s["kind"] == "paper", s.get("year", 0), min(order[n] for n in s["teaches"])))
    core["templates"].sort(key=lambda t: (GROUPS.index(t["group"]), t["title"]))
    write(OUT + "/core.json", core)
    return core


def coverage(graph, items):
    by = {n["id"]: {"session": 0, "problem": 0, "template": 0, "cards": 0, "paper": 0} for n in graph["nodes"]}
    for it in items:
        d = it["data"]
        if it["kind"] in ("session", "paper"):
            for n in d["teaches"]:
                by[n][it["kind"]] += 1
        elif it["kind"] == "problem":
            for n in [d["node"]] + d["also"]:
                by[n]["problem"] += 1
        elif it["kind"] == "template":
            by[d["node"]]["template"] += 1
        else:
            by[it["id"]]["cards"] += len(d["cards"])
    return by


def report(graph, items):
    by = coverage(graph, items)
    count = lambda k: sum(1 for i in items if i["kind"] == k)
    L = ["# Curriculum coverage", "", "Generated by `tools/content.py report`. Do not edit by hand.", "",
         "| | count |", "|---|---|"]
    L += ["| Ideas (rows) | %d |" % len(graph["ideas"]), "| Territories (columns) | %d |" % len(graph["lands"]), "| Nodes | %d |" % len(graph["nodes"]),
          "| Sessions | %d |" % count("session"), "| Paper missions | %d |" % count("paper"), "| Coding problems | %d |" % count("problem"),
          "| Handbook templates | %d |" % count("template"), "| Recall cards | %d |" % sum(len(i["data"]["cards"]) for i in items if i["kind"] == "cards"), ""]
    gap = lambda k: [n for n in by if not (by[n][k] if k != "session" else by[n]["session"] + by[n]["paper"])]
    for k, name in (("session", "Nodes no session or paper teaches"), ("problem", "Nodes without a coding problem"), ("cards", "Nodes without recall cards")):
        g = gap(k)
        L += ["## %s (%d)" % (name, len(g)), "", ", ".join("`%s`" % x for x in g) or "None.", ""]
    L += ["## Every node", "", "| Node | Title | Sessions | Papers | Problems | Templates | Cards |", "|---|---|---|---|---|---|---|"]
    for n in graph["nodes"]:
        b = by[n["id"]]
        L.append("| `%s` | %s | %d | %d | %d | %d | %d |" % (n["id"], n["title"], b["session"], b["paper"], b["problem"], b["template"], b["cards"]))
    open(os.path.join(ROOT, "docs/COVERAGE.md"), "w").write("\n".join(L) + "\n")


def main():
    cmd, args = (sys.argv + ["check"])[1], sys.argv[2:]
    if cmd == "_work":
        with open(args[0]) as f:
            todo, budget = json.load(f)
        r = work(todo, budget)
        with open(args[1], "w") as f:
            json.dump(r, f)
        return
    graph, items, errors = load()
    if cmd == "show":  # what the learner will see printed, so prose can be compared with evidence
        _, rec, _ = run_checks(items, args)
        for (k, i), r in rec.items():
            if not args or i in args or any(a in it["file"] for it in items if it["id"] == i for a in args):
                for n, out in r.items():
                    print("=== %s %s [%s]\n%s" % (k, i, n, out))
        return
    if args and cmd == "check":
        errors = [e for e in errors if any(a in e for a in args)]
    if cmd == "report":
        report(graph, items)
        return
    e2, rec, done = run_checks(items, args or None, budget=int(os.environ.get("CHECK_SECONDS", 55)))
    errors += e2
    for e in errors:
        print("FAIL " + e)
    print("%d items, %d newly executed, %d problems found" % (len(items), done, len(errors)))
    if cmd == "build":
        bad = {(i["kind"], i["id"]) for i in items if i["kind"] != "cards" and (i["kind"], i["id"]) not in rec}
        if bad or errors:
            print("not building: fix the failures first")
            sys.exit(1)
        core = build(graph, items, rec)
        report(graph, items)
        print("bundle: %d sessions, %d problems, %d templates, %d cards" % tuple(len(core[k]) for k in ("sessions", "problems", "templates", "cards")))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
