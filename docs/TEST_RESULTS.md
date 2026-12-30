# Test results

Version 1.3.0, 30 December 2026. Build machine: laptop, 8 GB RAM.

## Version 1.3.0: select, copy, paste

The walk described below, with a new last part. It holds a finger on a sentence, copies, pastes into the Bench and compares. Then it does the same with the copy button of a program. [Run 52757489699](https://github.com/Omdeepb69/low-rank/actions/runs/52757489699).

| Check | Android 8, 360 dp wide | Android 12, text 1.3 times larger | Android 15 |
|---|---|---|---|
| Start, quiz and the whole first lesson, as in 1.2.0 | passed | passed | passed |
| A word held, copied and pasted | passed | passed | passed |
| A program of 800 characters copied with the button | complete | complete | complete |
| All programs of the curriculum, and 4,000 random events ([run 52754784414](https://github.com/Omdeepb69/low-rank/actions/runs/52754784414)) | 487 of 487, no crash | 487 of 487, no crash | 487 of 487, no crash |

The walk copies with the keyboard's copy command. The menu entries "Copy" and "Select all" are pressed in `FlowTest`, which also checks that formulas arrive as TeX and that a long press on an open answer still answers.

## Version 1.2.0, used like a person

[`tools/walk.py`](../tools/walk.py) reads the screen, taps, and types on the real keyboard. It fails if the keyboard or the action bar covers the field or the button. [Run 52717741330](https://github.com/Omdeepb69/low-rank/actions/runs/52717741330).

| Check | Android 8, 360 dp wide | Android 12, text 1.3 times larger | Android 15 |
|---|---|---|---|
| Welcome, then "Start" opens a lesson | yes | yes | yes |
| A quiz with a right answer, "I do not know" and a repeated question | passed | passed | passed |
| All 14 steps of the first lesson, typed and tapped | passed | passed | passed |
| All programs of the curriculum, and 4,000 random events ([run 52714985224](https://github.com/Omdeepb69/low-rank/actions/runs/52714985224)) | 487 of 487, no crash | 487 of 487, no crash | 487 of 487, no crash |

Why it exists: in version 1.1.0 all tests were green, and yet the first screen after the welcome was a quiz nobody could answer. The tests checked that the button "Show the answer" worked, not that a learner had a way to answer. The same script, run on 1.1.0, found the quiz with no field and no choices on all three versions. While 1.2.0 was being built it also found a text field partly hidden behind the action bar, and a keyboard that reopened after each answer on Android 8.

## Version 1.1.0 on Android 8, 12 and 15

Emulators (x86_64) on GitHub's machines, started with [`device.yml`](../.github/workflows/device.yml). [Run 52691911017](https://github.com/Omdeepb69/low-rank/actions/runs/52691911017), 30 December 2026.

| Check | Android 8 (API 26) | Android 12 (API 31) | Android 15 (API 35) |
|---|---|---|---|
| Programs of the curriculum inside the installed app | 487 of 487 | 487 of 487 | 487 of 487 |
| Nine typical mistakes arrive as errors with the right line and kind | 9 of 9 | 9 of 9 | 9 of 9 |
| Optimised build: 4,000 random events with a fixed seed | no crash | no crash | no crash |
| Slowest program | 8.8 s | 8.1 s | 12.2 s |

These machines are faster than most phones.

## Version 1.0.0 on Android 12, in more detail

On a laptop, with an Android 12 emulator (x86_64, 2 cores, 1.4 GB RAM). `app/src/androidTest/.../OnDevice.kt` sends work to the real `:lab` process, the same way a screen does.

| Check | Result |
|---|---|
| Reference solutions of all 289 problems against visible and hidden tests | 289 pass |
| Every runnable program in sessions, papers and templates | 198 pass |
| Nine typical mistakes must come back as errors with the right line and kind | 9 of 9 (one label was wrong in the last full run, "index" filed as "shape"; corrected afterwards and rechecked on the build machine only) |
| Optimised release build, used through the screen: welcome, plan, session, recall, matrix, Bench with an error, endless loop and Stop, problem page, Back, restart with everything restored | passed. The loop, Stop, recall and restart steps ran on the build before the Back fix; the final build repeated the others without a crash |
| Cold start of the release build | about 0.3 to 0.4 s |
| Memory: app process, Python process after loading PyTorch | about 150 MB, about 270 MB (resident) |

Slowest programs on this device: `resnet-to-convnext` 21 s (shortened by a third afterwards), `patches-to-tokens` 19 s, ResNet study 15 s, ViT study 14 s, DDPM study 12 s. Most finish in well under two seconds.

### What the device test found

These problems were invisible on the build machine.

1. **Every PyTorch error killed the Python process**, even a simple shape mismatch. The installer had picked a newer C++ runtime than the one PyTorch was built with. The build now pins the matching one, and the test keeps it that way.
2. **Two threads were slower than one.** Android's build of PyTorch gains nothing from a second thread on large products and loses a factor of 2 to 3 on small networks. With one thread the ResNet study fell from 52 to 16 seconds.
3. **Back crashed the app** on Android 14 and older. `list.removeLast()` compiles, but older versions do not have it. The unit tests ran on Android 15 and could not see it.
4. A similar call would have crashed Android 8 when leaving the app. `lintEmuDebug` found it and now reports no issues. The compiled code was also scanned.
5. Error messages carried a C++ call stack. It is removed.

## On the build machine

| Check | Result |
|---|---|
| `tools/content.py check`: 622 content items. Every program runs, every solution passes, every starter fails, every wrong variant is rejected with the expected diagnosis | 0 problems |
| `TexTest`: every formula in the app is typeset | 2,611 formulas, 0 failures |
| `FsrsTest`, `EditingTest`, `ContentTest`, `MindTest`, `CopyTest`: memory model, editor, links between content, learner model, planner, formulas on the clipboard | 29 tests, 0 failures |
| `LiveLabTest`: the agents and networks in the live labs do what the texts say, over several seeds | 5 tests, 0 failures |
| Simulated learner who follows every plan | reaches all 159 nodes in 83 sessions, never meets a session before its foundations |
| `FlowTest`: real screens with the real engine: welcome, wrong and right solution, trace, session with restart, recall, Bench with curve, stop and error, navigation, training in the live labs. **Every question of every lesson** is answered or given up through the interface, and every starting level begins with a lesson | 19 tests, 0 failures |
| Code export of all 32 labs | every program runs |
| `ShotsTest`: phone dark and light, tablet, landscape, 320 dp with 1.5 times larger text | rendered and looked at |

## Not covered

See [Known limitations](KNOWN_LIMITATIONS.md). Most important: no run on a physical phone.
