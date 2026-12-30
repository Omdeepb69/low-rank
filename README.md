# Low Rank

[![Check](https://github.com/Omdeepb69/low-rank/actions/workflows/check.yml/badge.svg)](https://github.com/Omdeepb69/low-rank/actions/workflows/check.yml) [![Release](https://img.shields.io/github/v/release/Omdeepb69/low-rank)](https://github.com/Omdeepb69/low-rank/releases/latest)

![Screens](docs/screens/phone.png)

An Android app for learning deep learning, from the first line of Python to reproducing research papers. It works offline, and PyTorch runs on the phone itself.

The name is the method. Deep learning has hundreds of topics but few ideas. The curriculum is a matrix: 26 ideas (rows) by 15 places where they work (columns). Learn a row once, and each new cell in it is mostly familiar.

## Install

Download the APK from the [latest release](https://github.com/Omdeepb69/low-rank/releases/latest) on a phone with Android 8 or newer (64-bit ARM) and open it. Android asks for permission to install apps from this source. The app needs no account and no network.

## What is inside

| | |
|---|---|
| **Now** | One plan for the minutes you have: recall, learn, build. Every item says why it was chosen. |
| **Matrix** | The curriculum. A cell gets hotter as you explain, derive, build and fix, and cools as you forget. |
| **Practice** | 289 coding problems with visible and hidden tests, hints, solutions and a diagnosis of your mistake. |
| **Bench** | A Python editor with real PyTorch: files, curves, every variable with its shape, and a line-by-line trace. |
| **Shelf** | A searchable handbook of 75 templates, 17 paper missions and 32 interactive labs, from matrix products to diffusion, LSTM gates, GANs and a reinforcement learning grid world. Every lab can show itself as PyTorch code. |

82 sessions and 512 recall questions connect them.

![Four of the 32 labs: LSTM gates, a graph network, a GAN and a grid world](docs/screens/labs.png)

A bigger computer is optional. Run `python3 tools/lowrank_server.py` on it and enter the printed address and token in the app under Shelf, You. Bench then runs there.

## Build

You need JDK 17 or newer and the Android SDK (platform 36), plus a Python 3.8 environment at `tools/.venv38`. The build only needs the interpreter; checks and tests also need the two packages.

```
python3.8 -m venv tools/.venv38
tools/.venv38/bin/pip install numpy==1.19.5 torch==1.8.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

./gradlew :app:assemblePhoneRelease     # arm64 phones
./gradlew :app:assembleEmuRelease       # x86_64 emulator
./gradlew :app:testEmuDebugUnitTest     # logic, formulas, screens, whole learning paths
./gradlew :app:lintEmuDebug             # calls that older Android versions do not have
./gradlew :app:assembleEmuDebug :app:assembleEmuDebugAndroidTest   # then, on an emulator:
adb shell am instrument -w com.lowrank.app.test/com.lowrank.app.OnDevice   # all 487 programs inside the app
tools/.venv38/bin/python tools/content.py check    # runs every code block, solution and wrong variant
tools/.venv38/bin/python tools/content.py build && python3 tools/make_docs.py
```

Release builds are signed with the key described in `signing/signing.properties` (`store`, `alias`, `password`). The folder is excluded from version control. Without it, a build falls back to your debug key, and a phone will not accept it as an update of the published app.

## Release

Every push is checked by [`check.yml`](.github/workflows/check.yml): all programs in the curriculum, unit tests, screens and lint. To publish a version, raise `versionCode` and `versionName` in `app/build.gradle.kts`, optionally write `docs/releases/v1.2.0.md`, and push the matching tag:

```
git tag v1.2.0 && git push origin v1.2.0
```

Before that, `gh workflow run device.yml` runs the whole curriculum inside the app on emulated Android 8, 12 and 15, and `gh workflow run walk.yml` uses the app like a person: it reads the screen, taps, and types on the real keyboard through the start, a quiz and a whole lesson ([`tools/walk.py`](tools/walk.py)).

[`release.yml`](.github/workflows/release.yml) repeats the checks, builds and signs the APK, verifies the signature and creates the GitHub release. It needs the secrets `SIGNING_KEY` (the keystore in base64), `SIGNING_PASSWORD` and `SIGNING_ALIAS`, and the variable `SIGNING_SHA256` (the certificate's fingerprint).

## Documentation

| | |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Modules, processes, data formats, how to add content |
| [Methodology](docs/METHODOLOGY.md) | How the app teaches, with sources, and what is not known |
| [Curriculum](docs/CURRICULUM.md), [graph](docs/curriculum-graph.svg) | All 159 nodes and what each one builds on |
| [Coverage](docs/COVERAGE.md) | What exists for every node |
| [Challenges](docs/CHALLENGES.md), [templates](docs/TEMPLATES.md), [papers](docs/PAPERS.md) | Indexes |
| [Test results](docs/TEST_RESULTS.md) | What was checked, how, and the numbers |
| [Known limitations](docs/KNOWN_LIMITATIONS.md) | What does not work, or was not tested |

## License

[MIT](LICENSE) for the code and the learning content. The typeface and the libraries in the APK keep [their own licences](docs/licenses/THIRD_PARTY.md).
