# Architecture

One Android app, no server, no account. Kotlin and Jetpack Compose for everything you see, CPython 3.8 with PyTorch 1.8.1 for everything you run.

```
content/*.md ──tools/content.py──▶ assets/content/  ──▶ data/   ──▶ mind/   ──▶ ui/screens
 (written by hand)  checks, runs     core.json + one     Content     Learner      ui/labs
                    and compiles     file per item       Store       Planner      ui/kit
                                                                     Fsrs           │
app/src/main/python/lowrank  ◀── :lab process ◀── lab/ (Messenger, streaming) ◀─────┘
```

## Layers

| Package | Job | Knows about |
|---|---|---|
| `data` | `Content` reads the bundle, `Store` is the SQLite database of the learner | nothing above it |
| `mind` | `Fsrs` (memory), `Learner` (what you can do), `Planner` (what to do next) | `data` |
| `lab` | Runs Python: `DeviceLab` in a second process, `RemoteLab` on your own computer | nothing |
| `ui/kit` | Type, colour, formulas, code, editor, charts, controls | nothing about learning |
| `ui/labs` | 32 interactive labs, one registry | `kit`, `lab` |
| `ui/screens` | Screens. They hold no content and no learning rules | everything |

`App.kt` builds one `Services` object and hands it down. There is no dependency framework because there is one graph with eight objects in it.

## Decisions and their reasons

**Real PyTorch on the phone.** Exercises that only pretend to run teach the wrong thing. Chaquopy 16.1 is the last version that packages CPython 3.8, and 3.8 is the newest Python with an official-style Android build of PyTorch (1.8.1). The engine adds what newer code expects, such as `F.scaled_dot_product_attention` and `nn.RMSNorm` (`lowrank/compat.py`). Two alternatives were rejected: a pre-alpha third-party build of a newer version, and a server, which would break offline use.

**Python lives in its own process.** Python cannot be interrupted reliably. Stop therefore kills the `:lab` process, and the app starts a new one. A crash or an out-of-memory kill in user code never takes down the app or the text you typed. When the app leaves the screen and nothing runs, the process is released, which gives a few hundred megabytes back.

**The C++ runtime is pinned.** `chaquopy-libcxx==10000` is the version PyTorch was built with. A newer one makes every PyTorch error kill the process. Do not update it without running the device test.

**One thread.** Android's PyTorch gets slower with a second thread on networks of this size (measured, see `runner.warm`).

**The same engine everywhere.** `lowrank/runner.py` serves the phone, the content checker and the optional remote runner. If a solution passes on the build machine, the same code judges it on the phone.

**Diagnosis, not only pass or fail.** `lowrank/checks.py` compares wrong output with known mistake patterns (transposed axes, a constant factor, flipped sign, wrong axis of a softmax, lost gradient, wrong dtype) and returns one of 15 tags. `Learner` counts the tags, and `Planner` uses them.

**Content is data.** Everything taught sits in `content/` in a small text format (`content/AUTHORING.md`). `tools/content.py check` runs every code block, reference solution, starter, wrong variant and template, and caches results by hash. The app contains no topic names in code, except for the goals in `Planner`.

**One colour rule.** Colour only carries data. Heat (Crameri's *batlow*, readable with colour blindness and in greyscale) is the strength of what you know. Six inks mean tensor axes (B, T, C, H, V, space) and mean the same in formulas, code, shapes and drawings.

## Data

SQLite, one file, eight tables. `evidence` is append-only, and every estimate is recomputed from it at start, so a better learner model can be applied to old data. Android's own backup covers the file. Nothing is sent anywhere.

## Failure handling

| What fails | What happens |
|---|---|
| Endless loop | A time limit, then the process is killed. The editor keeps the code. |
| Out of memory in Python | The process dies, the app says so and starts a new one on the next run. |
| Exception in user code | Type, line, a likely cause and the shapes of the local tensors are shown. |
| App killed by Android | Navigation, code, session step and answers are restored from the database. |
| Content removed by an update | Saved places that no longer exist are dropped at start. |
| Remote computer not reachable | An error with the next step. The phone remains the default. |

## Building

See the README. The two flavours differ only in the native libraries: `phone` (arm64-v8a) and `emu` (x86_64).
