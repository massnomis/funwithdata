#!/usr/bin/env bash
# Ziondata iOS build gate (R6). Run on a Mac with Xcode selected.
#
#   ios/tools/gate.sh [--dry-run] [--record PATH] [--help]
#
# Steps, in order. The first failure stops the run, exits 1 and names the step:
#   preflight          macOS; git, xcodebuild and xcrun work; Xcode and SDK versions read
#   tree-clean         no uncommitted or untracked changes (ios/build is ignored)
#   data-copy          the Nadlan files copied by ios/Nadlan/tools/copy-data.sh are
#                      byte-identical to apps/nadlan2/data, and ios/README.md names each one
#   test:<App>         xcodebuild test for Bus2, BasketMap, SkyRadar, Nadlan
#   test:ZiondataKit   package tests in ios/ZiondataKit
#   release:<App>      Release build per app, unsigned (CODE_SIGNING_ALLOWED=NO)
#   tree-clean         again, so a build that edits tracked files cannot pass
#
# A gate record (default ios/build/gate-record.txt) is written only when every step
# passed and the tree is clean. Any old record is removed at the start of each run.
#
# Comment only: install requires matching gate record. The install script itself is
# held (R2) and does not exist yet.
#
# Environment overrides (used by ios/tools/test_gate.sh with stubbed commands):
#   GATE_ROOT, GATE_XCODEBUILD, GATE_XCRUN, GATE_UNAME, GATE_DEST, GATE_RECORD

set -euo pipefail

APPS="Bus2 BasketMap SkyRadar Nadlan"

usage() {
  cat <<'EOF'
Usage: ios/tools/gate.sh [--dry-run] [--record PATH] [--help]

  --dry-run      print the steps and commands that would run; run nothing; exit 0
  --record PATH  where to write the gate record (default ios/build/gate-record.txt)
  --help         show this text

Needs macOS with Xcode. A real gate run is NOT DONE on Windows or Linux hosts.
Exit codes: 0 pass (or dry-run), 1 a named step failed, 2 bad arguments.
EOF
}

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=${GATE_ROOT:-$(CDPATH= cd -- "$here/../.." && pwd)}

DRY=0
RECORD_ARG=""
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY=1 ;;
    --record)
      if [ $# -lt 2 ]; then echo "gate: --record needs a path" >&2; exit 2; fi
      RECORD_ARG=$2
      shift
      ;;
    *) echo "gate: unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

XCODEBUILD=${GATE_XCODEBUILD:-xcodebuild}
XCRUN=${GATE_XCRUN:-xcrun}
UNAME=${GATE_UNAME:-$(uname -s)}
DEST=${GATE_DEST:-platform=iOS Simulator,name=iPhone 16}
RELEASE_DEST="generic/platform=iOS Simulator"
RECORD=${RECORD_ARG:-${GATE_RECORD:-$ROOT/ios/build/gate-record.txt}}
LOGDIR="$ROOT/ios/build/gate-logs"
PROJ="$ROOT/ios/Ziondata.xcodeproj"

STEP=preflight
PASS_LINES=""
XCODE_LINE=""
SDK_VER=""
DATA_LINE=""

fail() {
  printf 'GATE FAILED at step: %s\n  %s\n' "$STEP" "$*" >&2
  exit 1
}

begin() {
  STEP=$1
  printf '== %s\n' "$STEP"
}

if [ "$DRY" -eq 1 ]; then
  cat <<EOF
gate dry run (nothing executed; this is not a gate pass)
root:     $ROOT
record:   $RECORD
steps:
  preflight        Darwin check; $XCODEBUILD -version; $XCRUN --sdk iphonesimulator --show-sdk-version
  tree-clean       git status --porcelain (ios/build excluded) must be empty
  data-copy        11 files from ios/Nadlan/tools/copy-data.sh: cmp vs apps/nadlan2/data; README names each
EOF
  for app in $APPS; do
    echo "  test:$app        $XCODEBUILD -project ios/Ziondata.xcodeproj -scheme $app -destination '$DEST' test"
  done
  echo "  test:ZiondataKit $XCODEBUILD -scheme ZiondataKit -destination '$DEST' test (in ios/ZiondataKit)"
  for app in $APPS; do
    echo "  release:$app     $XCODEBUILD -project ios/Ziondata.xcodeproj -scheme $app -configuration Release -destination '$RELEASE_DEST' CODE_SIGNING_ALLOWED=NO build"
  done
  echo "  tree-clean       again"
  echo "  record           write $RECORD only if all steps passed"
  exit 0
fi

rm -f "$RECORD"

preflight() {
  begin preflight
  if [ "$UNAME" != "Darwin" ]; then
    fail "needs macOS with Xcode (host reports: $UNAME). Use --dry-run to see the plan."
  fi
  command -v git >/dev/null 2>&1 || fail "git not found on PATH"
  [ -d "$PROJ" ] || fail "missing $PROJ"
  local v
  v=$("$XCODEBUILD" -version 2>/dev/null) || fail "xcodebuild -version failed; is Xcode selected (xcode-select -p)?"
  XCODE_LINE=$(printf '%s\n' "$v" | tr '\n' ' ' | sed -E 's/ +$//')
  SDK_VER=$("$XCRUN" --sdk iphonesimulator --show-sdk-version 2>/dev/null) || fail "xcrun could not report the iphonesimulator SDK"
  [ -n "$SDK_VER" ] || fail "empty iphonesimulator SDK version"
  mkdir -p "$LOGDIR"
  echo "xcode: $XCODE_LINE"
  echo "sdk: iphonesimulator $SDK_VER"
}

tree_clean() {
  begin tree-clean
  local dirty
  dirty=$(git -C "$ROOT" status --porcelain --untracked-files=all -- . ':(exclude)ios/build') \
    || fail "git status failed in $ROOT"
  if [ -n "$dirty" ]; then
    printf '%s\n' "$dirty" >&2
    fail "working tree is not clean. Commit or remove the changes above. No record is written for a dirty tree."
  fi
  echo "tree: clean"
}

data_copy() {
  begin data-copy
  local script="$ROOT/ios/Nadlan/tools/copy-data.sh"
  local readme="$ROOT/ios/README.md"
  [ -f "$script" ] || fail "missing $script"
  [ -f "$readme" ] || fail "missing $readme"
  local listed
  listed=$(sed -n 's/^for f in \(.*\); do$/\1/p' "$script")
  [ -n "$listed" ] || fail "could not read the copy list from copy-data.sh"
  local files=() f count=0 problems=""
  read -r -a files <<<"$listed"
  if [ "${#files[@]}" -ne 11 ]; then
    fail "copy-data.sh lists ${#files[@]} files; expected 11"
  fi
  for f in "${files[@]}"; do
    if [ ! -f "$ROOT/apps/nadlan2/data/$f" ] || [ ! -f "$ROOT/ios/Nadlan/Data/$f" ]; then
      problems="$problems
  missing on one side: $f"
      continue
    fi
    if ! cmp -s "$ROOT/apps/nadlan2/data/$f" "$ROOT/ios/Nadlan/Data/$f"; then
      problems="$problems
  differs from source: ios/Nadlan/Data/$f"
      continue
    fi
    if ! grep -qF "$f" "$readme"; then
      problems="$problems
  ios/README.md does not name: $f"
      continue
    fi
    count=$((count + 1))
  done
  if [ -n "$problems" ]; then
    fail "Nadlan data copy is stale (run: sh ios/Nadlan/tools/copy-data.sh):$problems"
  fi
  DATA_LINE="$count/11 byte-identical to apps/nadlan2/data; ios/README.md names 11/11"
  echo "data-copy: $DATA_LINE"
}

run_test() { # name, dir, xcodebuild args...
  local name=$1 dir=$2
  shift 2
  begin "test:$name"
  local log="$LOGDIR/test-$name.log"
  if ! (cd "$dir" && "$XCODEBUILD" "$@" test) >"$log" 2>&1; then
    tail -n 40 "$log" >&2
    fail "xcodebuild test failed for $name (full log: $log)"
  fi
  local summary executed failures
  summary=$(grep -E '^[[:space:]]*Executed [0-9]+ tests?, with [0-9]+ failures?' "$log" | tail -n 1) || true
  [ -n "$summary" ] || fail "no XCTest summary for $name (log: $log)"
  executed=$(printf '%s\n' "$summary" | sed -E 's/^[[:space:]]*Executed ([0-9]+) tests?.*/\1/')
  failures=$(printf '%s\n' "$summary" | sed -E 's/.*with ([0-9]+) failures?.*/\1/')
  if [ "$failures" -ne 0 ]; then
    fail "$name has $failures failing test(s) (log: $log)"
  fi
  PASS_LINES="$PASS_LINES
  $name: $((executed - failures)) passed"
  echo "tests $name: $((executed - failures)) passed"
}

run_release() { # app
  local app=$1
  begin "release:$app"
  local log="$LOGDIR/release-$app.log"
  if ! "$XCODEBUILD" -project "$PROJ" -scheme "$app" -configuration Release \
      -destination "$RELEASE_DEST" CODE_SIGNING_ALLOWED=NO build >"$log" 2>&1; then
    tail -n 40 "$log" >&2
    fail "Release build failed for $app (full log: $log)"
  fi
  echo "release $app: ok"
}

write_record() {
  begin record
  local commit
  commit=$(git -C "$ROOT" rev-parse HEAD) || fail "cannot read HEAD"
  mkdir -p "$(dirname -- "$RECORD")"
  local tmp="$RECORD.tmp.$$"
  {
    echo "# Ziondata iOS gate record"
    echo "# install requires matching gate record (comment only; the install script is held)"
    echo "result: PASS"
    echo "commit: $commit"
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host: $UNAME"
    echo "xcode: $XCODE_LINE"
    echo "sdk: iphonesimulator $SDK_VER"
    echo "destination: $DEST"
    echo "release_destination: $RELEASE_DEST (Release, CODE_SIGNING_ALLOWED=NO)"
    echo "tree: clean"
    echo "data_copy: $DATA_LINE"
    echo "tests_passed:$PASS_LINES"
    echo "release_builds: $APPS"
  } >"$tmp"
  mv "$tmp" "$RECORD"
  echo "record: $RECORD"
}

preflight
tree_clean
data_copy
for app in $APPS; do
  run_test "$app" "$ROOT/ios" -project "$PROJ" -scheme "$app" -destination "$DEST"
done
run_test ZiondataKit "$ROOT/ios/ZiondataKit" -scheme ZiondataKit -destination "$DEST"
for app in $APPS; do
  run_release "$app"
done
tree_clean
write_record
echo "GATE PASS"
