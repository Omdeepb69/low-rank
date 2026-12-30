#!/usr/bin/env bash
# Checks the app on the one connected emulator (x86_64). Build these first:
#   ./gradlew :app:assembleEmuRelease :app:assembleEmuDebug :app:assembleEmuDebugAndroidTest
# 1. The optimised release build starts, and survives thousands of random taps.
# 2. Every program of the curriculum runs on the PyTorch inside the installed app.
set -uo pipefail
app=com.lowrank.app; out=app/build/outputs/apk; seed=${SEED:-7}

adb uninstall $app >/dev/null 2>&1
adb install -r $out/emu/release/app-emu-release.apk || exit 1
adb logcat -c
adb shell am start -W -n $app/.MainActivity || exit 1
sleep 8; adb exec-out screencap -p > device-start.png
# Fixed seed: a failure can be repeated. No system keys, so the taps stay inside the app.
adb shell monkey -p $app -s "$seed" --throttle 60 --pct-syskeys 0 --pct-anyevent 0 --pct-appswitch 2 -v 4000 > monkey.txt 2>&1
adb exec-out screencap -p > device-end.png
adb logcat -d -b crash > crash.txt
if grep -qE "CRASH: $app|NOT RESPONDING: $app" monkey.txt || grep -q "Process: $app" crash.txt; then echo "::error::The app crashed"; cat crash.txt; tail -40 monkey.txt; exit 1; fi
grep -E "Events injected|Monkey finished" monkey.txt || { echo "::error::The random taps did not finish"; tail -40 monkey.txt; exit 1; }

adb uninstall $app >/dev/null
adb install -r $out/emu/debug/app-emu-debug.apk && adb install -r $out/androidTest/emu/debug/app-emu-debug-androidTest.apk || exit 1
bad=0; n=4
for i in $(seq 0 $((n - 1))); do
  adb shell am instrument -w -e part "$i/$n" $app.test/$app.OnDevice | sed -n 's/^INSTRUMENTATION_STATUS: line=//p' | tee part.txt
  grep -q "^part $i/$n: .* programs, 0 bad" part.txt || bad=1
done
[ $bad = 0 ] || { echo "::error::Some programs failed inside the app"; exit 1; }
