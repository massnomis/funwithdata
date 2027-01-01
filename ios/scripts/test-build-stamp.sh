#!/bin/sh
# Tests for build-stamp.sh and its wiring into the four apps. Runs on any
# machine with sh + git (no Xcode needed). Swift and simulator proof are NOT
# covered here; they need a Mac.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
IOS=$(cd "$HERE/.." && pwd)
REPO=$(git -C "$IOS" rev-parse --show-toplevel)
STAMP="$HERE/build-stamp.sh"
TMP=$(mktemp -d 2>/dev/null || mktemp -d -t zdstamp)
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
ok()   { pass=$((pass + 1)); echo "PASS $1"; }
bad()  { fail=$((fail + 1)); echo "FAIL $1"; }
check() { # check "name" command...
    name=$1; shift
    if "$@" >/dev/null 2>&1; then ok "$name"; else bad "$name"; fi
}
field() { # field <plist> <key> -> value of the <string> after <key>
    awk -v k="$2" '$0 ~ "<key>"k"</key>" {getline; gsub(/.*<string>|<\/string>.*/, ""); print; exit}' "$1"
}

# --- 1. Simulated run in the repo: stamp must match git rev-parse HEAD ---
OUT1="$TMP/run1"
SRCROOT="$IOS" CONFIGURATION=Debug ZD_STAMP_DIR="$OUT1" sh "$STAMP" >/dev/null
P1="$OUT1/BuildStamp.plist"
check "plist written" test -s "$P1"
want_commit=$(git -C "$REPO" rev-parse --short HEAD)
got_commit=$(field "$P1" commit)
if [ "$got_commit" = "$want_commit" ]; then ok "commit matches git rev-parse --short HEAD ($got_commit)"
else bad "commit: got '$got_commit' want '$want_commit'"; fi
if [ -n "$(git -C "$REPO" status --porcelain)" ]; then want_dirty=yes; else want_dirty=no; fi
if [ "$(field "$P1" dirty)" = "$want_dirty" ]; then ok "dirty flag matches git status (want $want_dirty)"
else bad "dirty flag mismatch (want $want_dirty)"; fi
[ "$(field "$P1" config)" = Debug ] && ok "config Debug recorded" || bad "config Debug"
[ "$(field "$P1" version)" = 0.1 ] && ok "version from ios/VERSION" || bad "version from ios/VERSION"
want_count=$(git -C "$REPO" rev-list --count HEAD)
[ "$(field "$P1" build)" = "$want_count" ] && ok "build = commit count ($want_count)" || bad "build count"

# --- 2. Release config is recorded as Release ---
OUT2="$TMP/run2"
SRCROOT="$IOS" CONFIGURATION=Release ZD_STAMP_DIR="$OUT2" sh "$STAMP" >/dev/null
[ "$(field "$OUT2/BuildStamp.plist" config)" = Release ] && ok "config Release recorded" || bad "config Release"

# --- 3. Unknown configuration is not passed through ---
OUT3="$TMP/run3"
SRCROOT="$IOS" CONFIGURATION='Foo$(x)' ZD_STAMP_DIR="$OUT3" sh "$STAMP" >/dev/null
[ "$(field "$OUT3/BuildStamp.plist" config)" = unknown ] && ok "odd config becomes unknown" || bad "odd config"

# --- 4. Git unavailable: stamped as unstamped, never a fake commit ---
OUT4="$TMP/run4"
SRCROOT="$IOS" CONFIGURATION=Debug ZD_STAMP_NO_GIT=1 ZD_STAMP_DIR="$OUT4" sh "$STAMP" >/dev/null
[ "$(field "$OUT4/BuildStamp.plist" commit)" = unstamped ] && ok "no git -> commit unstamped" || bad "no git -> unstamped"
[ "$(field "$OUT4/BuildStamp.plist" dirty)" = unknown ] && ok "no git -> dirty unknown" || bad "no git -> dirty unknown"
[ -z "$(field "$OUT4/BuildStamp.plist" build)" ] && ok "no git -> no build number" || bad "no git -> build number"

# --- 5. Not a repository (plain folder): unstamped ---
PLAIN="$TMP/plain"; mkdir -p "$PLAIN"
OUT5="$TMP/run5"
SRCROOT="$PLAIN" CONFIGURATION=Debug ZD_STAMP_DIR="$OUT5" sh "$STAMP" >/dev/null
[ "$(field "$OUT5/BuildStamp.plist" commit)" = unstamped ] && ok "non-repo -> unstamped" || bad "non-repo -> unstamped"

# --- 6. Missing output dir fails loudly ---
if env -u ZD_STAMP_DIR -u TARGET_BUILD_DIR -u UNLOCALIZED_RESOURCES_FOLDER_PATH sh "$STAMP" 2>/dev/null; then
    bad "missing output dir should fail"
else ok "missing output dir fails"; fi

# --- 7. Wiring: shared pieces exist in the repo ---
check "ios/VERSION holds 0.1" grep -qx '0.1' "$IOS/VERSION"
check "kit defines BuildStamp" grep -q 'struct BuildStamp' "$IOS/ZiondataKit/Sources/ZiondataKit/BuildStamp.swift"
check "kit defines BuildStampFooter" grep -q 'struct BuildStampFooter' "$IOS/ZiondataKit/Sources/ZiondataKit/BuildStamp.swift"
check "kit test exists" test -f "$IOS/ZiondataKit/Tests/ZiondataKitTests/BuildStampTests.swift"

# --- 8. Wiring: each app target has the Run Script phase, last ---
PBX="$IOS/Ziondata.xcodeproj/project.pbxproj"
phase_count=$(grep -c '"isa" = "PBXShellScriptBuildPhase"' "$PBX")
[ "$phase_count" = 4 ] && ok "four Run Script phases in pbxproj" || bad "expected 4 Run Script phases, found $phase_count"
for app in Bus2 BasketMap SkyRadar Nadlan; do
    # The application target's own line (not the Tests target).
    line=$(grep -F "\"name\" = \"$app\"; \"productName\" = \"$app\";" "$PBX" | grep '"productType" = "com.apple.product-type.application"' | head -1)
    # Last entry of its buildPhases tuple.
    last=$(printf '%s' "$line" | sed -n 's/.*"buildPhases" = (\([^)]*\)).*/\1/p' \
        | tr -d '"' | tr ',' '\n' | sed 's/ //g' | grep -v '^$' | tail -1)
    if [ -n "$last" ] && grep -q "^[[:space:]]*$last = {\"isa\" = \"PBXShellScriptBuildPhase\"" "$PBX"; then
        ok "$app: Run Script phase is last build phase"
    else bad "$app: Run Script phase is not last (last='$last')"; fi
done

# --- 9. Wiring: each MoreScreen shows the footer ---
for f in BasketMap/Sources/Other.swift Bus2/Sources/Menu.swift Nadlan/Sources/Menu.swift SkyRadar/Sources/Menu.swift; do
    check "$f shows BuildStampFooter" grep -q 'BuildStampFooter()' "$IOS/$f"
done

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
