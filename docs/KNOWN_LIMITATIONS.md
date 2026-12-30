# Known limitations

## Not tested

- **No physical phone.** The app was tested on x86_64 emulators with Android 8, 12 and 15 and in unit tests that render real screens. The arm64 package has the same source, content and library versions, and its signature and contents were checked, but nobody has run it yet. Do that first.
- **No learners.** The method follows published findings, but nobody has learned with this app yet. The planner's weights, the mastery threshold and the forgetting curve are starting values, not fitted ones.
- **TalkBack** was not used by a person. Controls have labels and roles, touch targets are at least 42 dp, and text scales, but that is not the same as a test with a screen reader user.
- **Running Bench code on your own computer.** The job runner inside `tools/lowrank_server.py` is used by the tests, but the connection from the app over a network was not tried.
- **GPU, multi-GPU and serving code** (AMP on CUDA, FSDP, DeepSpeed, Triton, CUDA C++, vLLM, PEFT, JAX) was checked for syntax and reviewed, not executed. The app marks those templates.

- **Recall choices were written, not measured.** Each of the 512 questions has one right and two wrong choices. The right one is the longest of the three in 275 of 512, so length gives a small hint. Nobody has checked yet which wrong choices are too easy.

## Technical limits

- **PyTorch 1.8.1 on Python 3.8.** It is the newest version with a working Android package for Python. A compatibility layer adds common newer functions. `torch.compile`, `torch.func` and Python 3.9+ syntax do not run on the phone. Lessons that show them say so.
- **CPU only.** Experiments are small on purpose: digits of 8x8 pixels, short texts, a few hundred steps. The heaviest lesson programs took 10 to 20 seconds on the emulator; most take under two. Each lesson has recorded output for that case.
- **Long runs in the background.** Android may stop the Python process when the app is not visible. Keep the app open during a long experiment.
- **Phones with 16 KB memory pages.** The native libraries were built for 4 KB pages. Some newest devices need the compatibility mode that Android offers for such apps, or may not run them at all.
- **Android 8, 12 and 15 are the versions the app ran on**, all emulated. The versions between them are covered by an automatic check for missing system functions, not by a run.
- **Labels inside charts and diagrams** are drawn, so they cannot be selected. In a lesson, a selection covers one step at a time. "Copy" writes formulas out as TeX, but other entries of the menu, such as "Translate", hand the text to other apps without them.
- **32-bit phones** are not supported.
- **The result of a test is not a proof.** Hidden tests catch the mistakes we thought of. Every problem has at least one wrong variant that the tests must reject, but an unusual wrong solution can still pass.

## Content

- **Uneven practice.** Predict, optimise and debug problems are fewer than build problems. `docs/COVERAGE.md` shows the count for every node.
- **Some problems appear only in Practice.** 88 of 289 belong to a topic but are not embedded in a session. The planner still picks them.
- **Paper missions are miniatures.** They test the direction of a claim on small data. Two of them partly disagree with the paper at this scale (DDPM's choice of target, and straight paths in Flow Matching), and the text says so. Most use one random seed.
- **Paper facts** such as dates, dataset sizes and reported numbers were written from knowledge and only partly checked against the originals. The link to each paper is in the mission.
- **English only.**

## Data

- Progress is stored on the phone. There is no account and no sync. Android's backup covers it if you have that turned on.
- Without the key in `signing/`, a new build cannot update an installed app. Uninstalling the old one deletes the progress.
