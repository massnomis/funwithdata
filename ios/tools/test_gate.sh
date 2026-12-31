#!/usr/bin/env bash
# Stubbed-command tests for ios/tools/gate.sh. No Xcode or macOS needed.
# Builds a throwaway git repo with the real copy-data.sh and 11 Nadlan files, and
# replaces xcodebuild and xcrun with stubs. Checks the record format, dry-run and
# help output, and that each failure stops the run at the named step.
#
#   bash ios/tools/test_gate.sh

set -u

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
gate="$here/gate.sh"
real_root=$(CDPATH= cd -- "$here/../.." && pwd)

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

NAMES="meta.json towns.json series.json national.json town_shapes.geojson hoods.geojson rent.json rooms.json quarters.json hood_extra.json valuation.json"

# ---- stubs -----------------------------------------------------------------
mkdir -p "$T/bin"
cat >"$T/bin/xcodebuild" <<'STUB'
#!/usr/bin/env bash
echo "$*" >>"${STUB_CALLS:-/dev/null}"
if [ "${1:-}" = "-version" ]; then
  printf 'Xcode 16.2\nBuild version 16C5032a\n'
  exit 0
fi
scheme=""; action=""; prev=""
for a in "$@"; do
  [ "$prev" = "-scheme" ] && scheme=$a
  case $a in
    test|build) action=$a ;;
  esac
  prev=$a
done
if [ "$action" = "build" ]; then
  if [ "${STUB_FAIL_RELEASE:-}" = "$scheme" ]; then
    echo "** BUILD FAILED **"; exit 65
  fi
  echo "** BUILD SUCCEEDED **"; exit 0
fi
if [ "$action" = "test" ]; then
  if [ -n "${STUB_TOUCH:-}" ] && [ "${STUB_TOUCH_SCHEME:-}" = "$scheme" ]; then
    echo touched >"$STUB_TOUCH"
  fi
  if [ "${STUB_NO_SUMMARY:-}" = "$scheme" ]; then
    echo "Test Suite 'All tests' passed"; echo "** TEST SUCCEEDED **"; exit 0
  fi
  n=${#scheme}
  f=0
  [ "${STUB_FAIL_TEST:-}" = "$scheme" ] && f=2
  echo "Test Suite 'All tests' finished"
  echo "	 Executed $n tests, with $f failures (0 unexpected) in 0.1 (0.1) seconds"
  if [ "$f" -gt 0 ]; then echo "** TEST FAILED **"; exit 65; fi
  echo "** TEST SUCCEEDED **"; exit 0
fi
exit 0
STUB
cat >"$T/bin/xcrun" <<'STUB'
#!/usr/bin/env bash
case " $* " in
  *" --show-sdk-version "*) echo "18.2" ;;
  *) echo "xcrun stub: unexpected $*" >&2; exit 1 ;;
esac
STUB
chmod +x "$T/bin/xcodebuild" "$T/bin/xcrun"

# ---- fake repo -------------------------------------------------------------
root="$T/root"
mkdir -p "$root/apps/nadlan2/data" "$root/ios/Nadlan/Data" "$root/ios/Nadlan/tools" \
         "$root/ios/Ziondata.xcodeproj" "$root/ios/ZiondataKit"
for f in $NAMES; do
  printf 'data %s\n' "$f" >"$root/apps/nadlan2/data/$f"
  cp "$root/apps/nadlan2/data/$f" "$root/ios/Nadlan/Data/$f"
done
cp "$real_root/ios/Nadlan/tools/copy-data.sh" "$root/ios/Nadlan/tools/copy-data.sh"
for f in $NAMES; do echo "- $f"; done >"$root/ios/README.md"
git -C "$root" init -q
git -C "$root" config core.autocrlf false
git -C "$root" add -A
git -C "$root" -c user.name=gate-test -c user.email=gate-test@example.invalid commit -qm init

pass=0
failn=0
ok() { pass=$((pass + 1)); echo "ok   - $1"; }
bad() { failn=$((failn + 1)); echo "FAIL - $1"; }
check() { # description, command...
  local desc=$1
  shift
  if "$@"; then ok "$desc"; else bad "$desc"; fi
}

OUT=""
RC=0
run() { # env assignments and command, e.g. run STUB_FAIL_TEST=SkyRadar bash "$gate"
  rm -rf "$T/calls" "$root/ios/build"
  RC=0
  OUT=$(env GATE_ROOT="$root" GATE_UNAME=Darwin \
    GATE_XCODEBUILD="$T/bin/xcodebuild" GATE_XCRUN="$T/bin/xcrun" \
    STUB_CALLS="$T/calls" "$@" 2>&1) || RC=$?
}
record="$root/ios/build/gate-record.txt"

has() { printf '%s\n' "$OUT" | grep -qF -- "$1"; }
rc_nonzero() { [ "$RC" -ne 0 ]; }
no_record() { [ ! -e "$record" ]; }
called() { [ -f "$T/calls" ] && grep -qF -- "$1" "$T/calls"; }
not_called() { [ ! -f "$T/calls" ] || ! grep -qF -- "$1" "$T/calls"; }

# ---- help and dry run ------------------------------------------------------
run bash "$gate" --help
check "--help exits 0" [ "$RC" -eq 0 ]
check "--help mentions --dry-run" has "--dry-run"

run bash "$gate" --bogus
check "unknown argument exits 2" [ "$RC" -eq 2 ]

run GATE_UNAME=Linux bash "$gate" --dry-run
check "--dry-run exits 0 on a non-Mac host" [ "$RC" -eq 0 ]
check "--dry-run lists the four test steps" has "test:SkyRadar"
check "--dry-run lists the Release builds" has "release:Nadlan"
check "--dry-run says it is not a gate pass" has "not a gate pass"
check "--dry-run runs no xcodebuild" [ ! -f "$T/calls" ]
check "--dry-run writes no record" no_record

# ---- non-Mac refuses -------------------------------------------------------
run GATE_UNAME=Linux bash "$gate"
check "non-Mac run fails" rc_nonzero
check "non-Mac run names preflight" has "GATE FAILED at step: preflight"
check "non-Mac run writes no record" no_record

# ---- happy path: record format --------------------------------------------
run bash "$gate" --record "$record"
check "happy path exits 0" [ "$RC" -eq 0 ]
check "happy path prints GATE PASS" has "GATE PASS"
check "record file written" [ -f "$record" ]
commit=$(git -C "$root" rev-parse HEAD)
check "record has result: PASS" grep -qx "result: PASS" "$record"
check "record has commit" grep -qx "commit: $commit" "$record"
check "record has Xcode version" grep -qx "xcode: Xcode 16.2 Build version 16C5032a" "$record"
check "record has SDK" grep -qx "sdk: iphonesimulator 18.2" "$record"
check "record has data-copy 11/11" grep -q "^data_copy: 11/11 byte-identical" "$record"
check "record has tree clean" grep -qx "tree: clean" "$record"
check "record has install comment" grep -qx "# install requires matching gate record (comment only; the install script is held)" "$record"
check "record counts Bus2 passes (4)" grep -qx "  Bus2: 4 passed" "$record"
check "record counts BasketMap passes (9)" grep -qx "  BasketMap: 9 passed" "$record"
check "record counts SkyRadar passes (8)" grep -qx "  SkyRadar: 8 passed" "$record"
check "record counts Nadlan passes (6)" grep -qx "  Nadlan: 6 passed" "$record"
check "record counts ZiondataKit passes (11)" grep -qx "  ZiondataKit: 11 passed" "$record"
check "Release builds run unsigned" called "CODE_SIGNING_ALLOWED=NO"

# ---- failures stop at the named step ---------------------------------------
run STUB_FAIL_TEST=SkyRadar bash "$gate"
check "failing test exits non-zero" rc_nonzero
check "failing test names test:SkyRadar" has "GATE FAILED at step: test:SkyRadar"
check "failing test writes no record" no_record
check "failing test stops before Nadlan" not_called "-scheme Nadlan"

run STUB_FAIL_RELEASE=Nadlan bash "$gate"
check "failing Release build exits non-zero" rc_nonzero
check "failing Release names release:Nadlan" has "GATE FAILED at step: release:Nadlan"
check "failing Release writes no record" no_record

run STUB_NO_SUMMARY=BasketMap bash "$gate"
check "missing XCTest summary fails" rc_nonzero
check "missing summary names test:BasketMap" has "GATE FAILED at step: test:BasketMap"
check "missing summary writes no record" no_record

# ---- tree cleanliness ------------------------------------------------------
echo stray >"$root/stray.txt"
run bash "$gate"
check "untracked file fails tree-clean" has "GATE FAILED at step: tree-clean"
check "untracked file fails the run" rc_nonzero
check "untracked file stops before any build" not_called "-scheme"
check "untracked file writes no record" no_record
rm -f "$root/stray.txt"

rm -f "$root/touched.txt"
run STUB_TOUCH="$root/touched.txt" STUB_TOUCH_SCHEME=Bus2 bash "$gate" --record "$record"
check "build that dirties the tree fails at the second tree-clean" has "GATE FAILED at step: tree-clean"
check "dirty-after-build writes no record" no_record
rm -f "$root/touched.txt"

# ---- data copy -------------------------------------------------------------
echo "changed" >>"$root/ios/Nadlan/Data/rooms.json"
git -C "$root" -c user.name=gate-test -c user.email=gate-test@example.invalid commit -qam "stale rooms"
run bash "$gate"
check "stale rooms.json fails data-copy" has "GATE FAILED at step: data-copy"
check "stale rooms.json is named" has "ios/Nadlan/Data/rooms.json"
check "stale rooms.json stops before tests" not_called "-scheme"
check "stale rooms.json writes no record" no_record
git -C "$root" reset -q --hard HEAD~1

sed -i.bak '/rooms\.json/d' "$root/ios/README.md" && rm -f "$root/ios/README.md.bak"
git -C "$root" -c user.name=gate-test -c user.email=gate-test@example.invalid commit -qam "readme drops rooms"
run bash "$gate"
check "README missing a file fails data-copy" has "GATE FAILED at step: data-copy"
check "README missing a file is named" has "ios/README.md does not name: rooms.json"
git -C "$root" reset -q --hard HEAD~1

# ---- summary ---------------------------------------------------------------
echo
echo "passed: $pass  failed: $failn"
[ "$failn" -eq 0 ]
