#!/bin/sh
# The pilot PR was pushed as a text-only snapshot, so binary files
# (font, icons, goldens, gradle wrapper jar) are not in git yet.
# This fetches the one binary the build needs: Noto Sans Hebrew (OFL).
set -eu
cd "$(dirname "$0")/.."
mkdir -p assets/fonts
curl -sL -o assets/fonts/NotoSansHebrew-Regular.ttf \
  'https://github.com/google/fonts/raw/main/ofl/notosanshebrew/NotoSansHebrew%5Bwdth%2Cwght%5D.ttf'
echo "font fetched; icons/goldens still need a binary push (see README)"
