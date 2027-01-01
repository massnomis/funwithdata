#!/bin/sh
# Build stamp for the four iPhone apps (Bus2, BasketMap, SkyRadar, Nadlan).
#
# Run from an Xcode "Build stamp" Run Script phase, last in each app target.
# It writes BuildStamp.plist into the app bundle's resources, and on a Mac
# with PlistBuddy it sets CFBundleShortVersionString (from ios/VERSION) and
# CFBundleVersion (git commit count).
#
# Honesty rule: if git is missing or SRCROOT is not a repository, the commit
# is written as "unstamped". Never invent a commit.
#
# Xcode inputs: SRCROOT, CONFIGURATION, TARGET_BUILD_DIR,
#   UNLOCALIZED_RESOURCES_FOLDER_PATH, INFOPLIST_PATH.
# Test seams: ZD_STAMP_DIR (output dir), ZD_STAMP_NO_GIT=1 (behave as if git
# were missing).

set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SRCROOT=${SRCROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}

OUT_DIR=${ZD_STAMP_DIR:-${TARGET_BUILD_DIR:-}/${UNLOCALIZED_RESOURCES_FOLDER_PATH:-}}
if [ "$OUT_DIR" = "/" ] || [ -z "${OUT_DIR%/}" ]; then
    echo "build-stamp: no output directory (run from Xcode or set ZD_STAMP_DIR)" >&2
    exit 1
fi

commit=unstamped
dirty=unknown
count=""
if [ "${ZD_STAMP_NO_GIT:-0}" != "1" ] && command -v git >/dev/null 2>&1 \
   && git -C "$SRCROOT" rev-parse --verify -q HEAD >/dev/null 2>&1; then
    commit=$(git -C "$SRCROOT" rev-parse --short HEAD)
    count=$(git -C "$SRCROOT" rev-list --count HEAD)
    if [ -n "$(git -C "$SRCROOT" status --porcelain 2>/dev/null)" ]; then
        dirty=yes
    else
        dirty=no
    fi
fi

config=${CONFIGURATION:-unknown}
case "$config" in
    Debug|Release) ;;
    *) config=unknown ;;
esac

version=$( (tr -d "[:space:]" < "$SRCROOT/VERSION") 2>/dev/null )
[ -n "$version" ] || version=unknown
case "$version" in
    *[!0-9A-Za-z._-]*) version=unknown ;;
esac

date_utc=$(date -u +%Y-%m-%d)

mkdir -p "$OUT_DIR" || exit 1
cat > "$OUT_DIR/BuildStamp.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>commit</key>
	<string>$commit</string>
	<key>dirty</key>
	<string>$dirty</string>
	<key>config</key>
	<string>$config</string>
	<key>date</key>
	<string>$date_utc</string>
	<key>version</key>
	<string>$version</string>
	<key>build</key>
	<string>$count</string>
</dict>
</plist>
EOF

echo "build-stamp: commit=$commit dirty=$dirty config=$config date=$date_utc version=$version build=$count"

# Mac only: put the version and build number into the built Info.plist.
# Skipped when unstamped, so an unstamped build keeps the project values.
PB=/usr/libexec/PlistBuddy
INFO="${TARGET_BUILD_DIR:-}/${INFOPLIST_PATH:-}"
if [ -x "$PB" ] && [ -f "$INFO" ] && [ "$commit" != unstamped ]; then
    [ "$version" != unknown ] && { "$PB" -c "Set :CFBundleShortVersionString $version" "$INFO" 2>/dev/null \
        || "$PB" -c "Add :CFBundleShortVersionString string $version" "$INFO"; }
    [ -n "$count" ] && { "$PB" -c "Set :CFBundleVersion $count" "$INFO" 2>/dev/null \
        || "$PB" -c "Add :CFBundleVersion string $count" "$INFO"; }
fi

exit 0
