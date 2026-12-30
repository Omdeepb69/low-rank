#!/usr/bin/env python3
"""Uses the installed app on an emulator the way a person does: reads the screen, taps, types on the real keyboard.

    python3 tools/walk.py out_folder [--sessions first-function,contraction] [--probe]

It fails when something that should be there is missing, when the keyboard covers the field being typed in or the
button that checks it, or when the app crashes. A screenshot of every step lands in the folder.
Correct answers come from the content files, so whole lessons can be worked through.
"""
import json, os, re, subprocess, sys, time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTENT = os.path.join(ROOT, "app/src/main/assets/content")
APP = "com.lowrank.app"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
arg = lambda n, d="": sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
CORE = json.load(open(CONTENT + "/core.json"))
shots = 0


def adb(*a, binary=False, check=False):
    r = subprocess.run(["adb", *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
    if check and r.returncode:
        raise RuntimeError(" ".join(a) + ": " + r.stderr.decode())
    return r.stdout if binary else r.stdout.decode(errors="replace")


def sh(cmd):
    return adb("shell", cmd)


class Node:
    def __init__(self, e):
        self.text, self.desc, self.cls = e.get("text") or "", e.get("content-desc") or "", e.get("class") or ""
        self.on, self.tap, self.focus = e.get("enabled") == "true", e.get("clickable") == "true", e.get("focused") == "true"
        self.x1, self.y1, self.x2, self.y2 = map(int, re.findall(r"-?\d+", e.get("bounds")))
    mid = property(lambda s: ((s.x1 + s.x2) // 2, (s.y1 + s.y2) // 2))
    field = property(lambda s: "EditText" in s.cls)
    def __repr__(self):
        return "%r%s [%d,%d][%d,%d]" % (self.text or self.desc, "" if self.on else " (off)", self.x1, self.y1, self.x2, self.y2)


def screen():
    for _ in range(6):
        sh("uiautomator dump /sdcard/w.xml")
        x = adb("exec-out", "cat", "/sdcard/w.xml")
        if x.startswith("<?xml"):
            n = [Node(e) for e in ET.fromstring(x[:x.rindex(">") + 1]).iter("node")]
            if any(e.y2 > e.y1 for e in n):
                return n
        time.sleep(.6)
    raise RuntimeError("the screen cannot be read")


def size():
    w, h = re.findall(r"(\d+)x(\d+)", sh("wm size"))[-1]
    return int(w), int(h)


W, H = size()
DENSITY = int(re.findall(r"\d+", sh("wm density"))[-1])


def picture(*how):
    """A screenshot. Emulators sometimes return an empty one, or half of one."""
    for _ in range(6):
        raw = adb("exec-out", "screencap", *how, binary=True)
        whole = raw.endswith(b"IEND\xaeB`\x82") if how else len(raw) > 5000 and len(raw) >= 12 + 4 * int.from_bytes(raw[:4], "little") * int.from_bytes(raw[4:8], "little")
        if whole:
            return raw
        time.sleep(1)
    raise RuntimeError("the emulator gives no screenshots")


def keyboard():
    """Top edge of the keyboard as seen on the screen, or the bottom of the screen when it is closed.

    The app is dark and the keyboard is light, so the longest light stretch along the left edge is the keyboard.
    """
    if "mInputShown=true" not in sh("dumpsys input_method | grep mInputShown"):
        return H
    raw = picture()
    pw, ph = int.from_bytes(raw[:4], "little"), int.from_bytes(raw[4:8], "little")
    head = len(raw) - pw * ph * 4
    x = pw // 2 - int(pw * .485)
    light = [min(raw[o:o + 3]) > 150 for o in (head + (y * pw + x) * 4 for y in range(ph))]
    best = (0, H)
    y = 0
    while y < ph:
        if light[y]:
            a = y
            while y < ph and light[y]:
                y += 1
            best = max(best, (y - a, a))
        y += 1
    if best[0] < ph * .15:
        return H
    scale = min(pw / W, ph / H)                       # a small screen is drawn in the middle of the real one
    return int((best[1] - (ph - H * scale) / 2) / scale)


def shot(name):
    global shots
    shots += 1
    open("%s/%03d.xml" % (OUT, shots), "w").write(adb("exec-out", "cat", "/sdcard/w.xml"))
    open("%s/%03d-%s.png" % (OUT, shots, re.sub(r"\W+", "-", name)[:40]), "wb").write(picture("-p"))


class Missing(Exception):
    pass


def say(*a):
    print(*a, flush=True)


def swipe(up=True, part=.38):
    a, b = int(H * (.5 + part / 2)), int(H * (.5 - part / 2))
    if keyboard() < H:
        a, b = int(H * .36), int(H * .18)   # above the bar, and above the tips some keyboards show
    sh("input swipe %d %d %d %d 260" % ((W // 2, a, W // 2, b) if up else (W // 2, b, W // 2, a)))
    time.sleep(.7)


def find(want, exact=True, scroll=8, clickable=False, off=False, up=True):
    f = want if callable(want) else (lambda n: (n.text == want or n.desc == want) if exact else want in n.text or want in n.desc)
    last = None
    if scroll == 0:                       # nothing to scroll for: look again while the screen settles
        for _ in range(4):
            hits = [n for n in screen() if f(n) and n.y2 - n.y1 > 8 and 40 < n.mid[1] < keyboard() and (not clickable or n.tap) and (off or n.on)]
            if hits:
                return hits[-1]
            time.sleep(.5)
    for i in range(scroll + 1):
        nodes = screen()
        kb = keyboard()
        hits = [n for n in nodes if f(n) and n.y2 - n.y1 > 8 and n.mid[1] < kb and n.mid[1] > 40 and (not clickable or n.tap) and (off or n.on)]
        if hits:
            return hits[-1]
        now = [(n.text, n.y1) for n in nodes]
        if i < scroll:
            if now == last:
                break
            last = now
            swipe(up)
    raise Missing("not on the screen: %s\n   seen: %s" % (want if isinstance(want, str) else "element", [n for n in screen() if n.text or n.desc][:40]))


def tap(want, wait=.9, **k):
    n = find(want, **k)
    sh("input tap %d %d" % n.mid)
    time.sleep(wait)
    return n


def there(want, **k):
    exact = k.pop("exact", True)
    f = want if callable(want) else (lambda n: (n.text == want or n.desc == want) if exact else want in n.text or want in n.desc)
    return next((n for n in screen() if f(n) and n.y2 - n.y1 > 8), None)


def type_in(n, text, button=None):
    """Tap a field, type, and insist that the learner can see the field and the button above the keyboard."""
    sh("input tap %d %d" % n.mid)
    time.sleep(1.6)
    kb = keyboard()
    f = [x for x in screen() if x.field and x.focus]
    shot("typing")
    if not f:
        raise Missing("the field did not take the focus")
    if kb == H:
        say("   note: no keyboard came up")
    if f[0].y2 > kb + 4 or f[0].y1 < 0:
        raise Missing("the keyboard (top %d) covers the field %s" % (kb, f[0]))
    if button and not [x for x in screen() if x.text == button and x.y2 <= kb + 4]:
        raise Missing("the keyboard (top %d) covers the button %r" % (kb, button))
    if button:                              # its text sits 24 dp below the edge of the bar
        edge = [x for x in screen() if x.text == button][-1].y1 - 24 * DENSITY // 160
        if f[0].y2 > edge + 4:
            raise Missing("the bar (from %d) covers the field %s" % (edge, f[0]))
    q = text.replace("\\", "\\\\").replace(" ", "%s")
    q = re.sub(r"([()<>|;&*~\"'`$\[\]{}#!?])", r"\\\1", q)
    if q:
        sh("input text " + q)
        time.sleep(.5)


def plain(s):
    """What the screen shows for a piece of inline markdown without formulas."""
    return re.sub(r"\*\*|`", "", s)


def option(n, t):
    return n.on and n.desc == plain(t)


def bar(label, **k):
    return tap(label, scroll=0, **k)


def tabs():
    """The five tabs are in place. Some versions report no position for what is near the bottom edge."""
    for _ in range(5):
        n = {x.text: x for x in screen() if x.text}
        if all(t in n for t in ("Now", "Matrix", "Practice", "Bench", "Shelf")):
            return
        time.sleep(.5)
    raise Missing("the tabs are gone")


def go(tab):
    """Taps a tab. Where its position is not reported, it follows from the layout: 28 dp above the three system buttons."""
    n = next(x for x in screen() if x.text == tab)
    if n.y2 > n.y1:
        x, y = n.mid
    else:
        words = ["Now", "Matrix", "Practice", "Bench", "Shelf"]
        w = [len(t) + 3 for t in words]
        i = words.index(tab)
        x, y = int(W * (sum(w[:i]) + w[i] / 2) / sum(w)), H - (48 + 28) * DENSITY // 160
    sh("input tap %d %d" % (x, y))
    time.sleep(1.6)


def lesson(sid):
    blocks = json.load(open("%s/session/%s.json" % (CONTENT, sid)))["blocks"]
    say("lesson", sid, len(blocks), "steps")
    tabs()
    for i, b in enumerate(blocks):
        k = b["k"]
        say("  step", i + 1, k)
        if k == "predict":
            wrong = next(o for o in b["opts"] if not o["ok"])
            right = next(o for o in b["opts"] if o["ok"])
            if "$" in right["t"]:
                bar("Show me")
            else:
                if i % 2 and "$" not in wrong["t"]:
                    tap(lambda n: option(n, wrong["t"]))
                tap(lambda n: option(n, right["t"]))
        elif k == "number":
            type_in(find(lambda n: n.field), "%g" % b["answer"], "Check")
            bar("Check")
        elif k == "fill":
            for j, v in enumerate(b["blanks"]):
                if j == 1:                            # the Enter key leads to the next blank
                    sh("input keyevent 66")
                    time.sleep(1.2)
                    f = [x for x in screen() if x.field and x.focus]
                    if not f or f[0].text == b["blanks"][0][0]:
                        raise Missing("Enter did not lead to the next blank: %s" % f)
                type_in(find("Blank %d" % (j + 1)), v[0], "Check")
            bar("Check")
        elif k == "shapes":
            for j, r in enumerate(b["rows"]):
                type_in(find("Shape %d" % (j + 1)), ", ".join(map(str, r["dims"])), "Check")
            bar("Check")
        elif k == "parsons":
            for l in b["lines"]:
                find_any(l)
            bar("Check")
        elif k == "bug":
            tap(lambda n: n.desc.startswith("Line %d:" % (b["line"] + 1)))
        elif k == "reflect":
            type_in(find(lambda n: n.field), "because the slope is one", "Compare")
            bar("Compare")
            tap("Yes")
        if k in ("number", "fill", "shapes", "reflect"):
            time.sleep(.8)
            if keyboard() < H:
                raise Missing("the keyboard stays open after the answer")
        shot("%s-%d-%s" % (sid, i + 1, k))
        if k == "text" and i + 1 < len(blocks) and blocks[i + 1]["k"] == "code":
            continue                                  # a text and its program share one page
        bar("Finish" if i == len(blocks) - 1 else "Continue", wait=1.3)
    find("What changed")
    shot(sid + "-done")


def find_any(line):
    """A line may be above or below what is visible."""
    f = lambda n: n.on and n.desc.strip() == line.strip()
    try:
        tap(f)
    except Missing:
        tap(f, up=False)


def recall():
    """Answers every waiting question: some right, one wrong, one not known."""
    n = 0
    while not there("Done", exact=False) and n < 30:
        find(lambda x: bool(re.fullmatch(r"\d+ left", x.text)), scroll=0)
        if n == 0:
            shot("recall")
        card = None
        texts = [re.sub(r"\W+", "", x.text) for x in screen()]
        for c in CORE["cards"]:
            if "$" not in c["q"] and re.sub(r"\W+", "", plain(c["q"])) in texts:
                card = c
        if card and "$" not in card["right"] and n != 1:
            say("  answering", card["q"])
            tap(lambda x: option(x, card["right"]))
            find("Right.")
        else:
            tap("I do not know")
        if n < 3:
            shot("recall-answered")
        tap("Next", scroll=0)
        n += 1
    say("recall:", n, "questions answered")
    if not n:
        raise Missing("no question could be answered")


def fresh(level="I write Python"):
    sh("am force-stop " + APP)
    sh("pm clear " + APP)
    sh("am start -W -n %s/.MainActivity" % APP)
    time.sleep(4)
    shot("welcome")
    tap("Begin")
    tap(level, exact=False)
    shot("welcome-level")
    tap("Next")
    shot("welcome-goal")
    tap("Show me the first step", wait=1.6)
    shot("first-plan")


def probe():
    """What a new learner met in version 1.1.0."""
    fresh()
    tap(lambda n: n.text.startswith("Start,"), wait=2)
    shot("start-leads-to")
    say("first screen:", [n for n in screen() if n.text][:12])
    say("fields to answer in:", len([n for n in screen() if n.field]))
    fresh("I have never programmed")
    tap(lambda n: n.text.startswith("Start,"), wait=2)
    for i in range(5):
        if i in (2, 4):
            b = json.load(open(CONTENT + "/session/first-function.json"))["blocks"][i]
            tap(lambda n: option(n, next(o for o in b["opts"] if o["ok"])["t"]))
        tap("Continue", wait=1.4)
    type_in(find(lambda n: n.field), "2", "Check")


def copying():
    """Holds a finger on a sentence, copies, and pastes into the Bench. Then the copy button of a program."""
    t = CORE["templates"][0]
    t = json.load(open("%s/template/%s.json" % (CONTENT, t["id"])))

    def pasted():
        """What the Bench editor gained."""
        go("Bench")
        e = find(lambda n: n.field, scroll=0)
        before = e.text
        sh("input tap %d %d" % e.mid)
        time.sleep(1.4)
        sh("input keyevent 279")                      # paste
        time.sleep(1)
        after = [n for n in screen() if n.field][0].text
        shot("pasted")
        a = 0
        while a < min(len(before), len(after)) and before[a] == after[a]:
            a += 1
        z = 0
        while z < min(len(before), len(after)) - a and before[-1 - z] == after[-1 - z]:
            z += 1
        if keyboard() < H:
            sh("input keyevent BACK")
            time.sleep(.8)
        return after[a:len(after) - z]

    def open_template():
        go("Shelf")
        tap(t["title"], wait=1.4)

    open_template()
    n = find(plain(t["what"]))
    x, y = n.x1 + (n.x2 - n.x1) // 4, n.y1 + (n.y2 - n.y1) // 4
    sh("input swipe %d %d %d %d 1100" % (x, y, x, y))
    time.sleep(1.2)
    shot("selected")
    sh("input keyevent 278")                          # copy
    time.sleep(.6)
    got = pasted().strip()
    say("copied from the text: %r" % got)
    if len(got) < 2 or got not in plain(t["what"]):
        raise Missing("text could not be selected and copied: %r" % got)
    open_template()
    n = min((n for n in screen() if n.desc == "Copy code" and n.y2 > n.y1), key=lambda n: n.y1)   # the first program on the page
    sh("input tap %d %d" % n.mid)
    time.sleep(.5)
    shot("copy-button")
    got = pasted()
    say("copied with the button: %d of %d characters" % (len(got), len(t["code"])))
    if len(got) < len(t["code"]) * .9:                # what stands at both ends of the editor may hide a few
        raise Missing("the program was not copied: %r" % got[:200])


def crashed():
    return "Process: " + APP in adb("logcat", "-d", "-b", "crash")


def main():
    adb("logcat", "-c")
    sh("settings put secure show_ime_with_hard_keyboard 1")
    ok = True
    try:
        if "--probe" in sys.argv:
            probe()
        else:
            fresh()
            tabs()
            tap(lambda n: n.text.startswith("Start,"), wait=2)
            say("first screen after Start:", [n.text for n in screen() if n.text][:4])
            sh("input keyevent BACK")
            time.sleep(1)
            tap("Quick check", exact=False, wait=1.5)
            tabs()
            recall()
            fresh("I have never programmed")
            tap(lambda n: n.text.startswith("Start,"), wait=2)
            lesson("first-function")
            tap("Done", wait=1.5, scroll=0)
            copying()
    except Exception as e:
        ok = False
        shot("FAILED")
        say("::error::%s: %s" % (type(e).__name__, e))
    if crashed():
        ok = False
        say("::error::the app crashed\n" + adb("logcat", "-d", "-b", "crash"))
    say("walk", "passed" if ok else "FAILED")
    sys.exit(0 if ok else 1)


main()
