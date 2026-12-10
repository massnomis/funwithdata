#!/bin/bash
# Daily refresh of resale deals from over.org.il, run by the launchd agent
# com.funwithdata.nadlan-refresh (see ops/README.md). Safe to run by hand too.
#
# Re-fetches the last DAYS days (default 90) and replaces those dates in data/nadlan.sqlite.
# The app picks the new deals up within an hour (its deal caches expire hourly); no restart.
set -u

HERE="$(cd "$(dirname "$0")/.." && pwd)"          # nadlan_prices/
PYTHON="${PYTHON:-/usr/local/bin/python3.11}"
DAYS="${DAYS:-90}"
LOG="${LOG:-$HOME/Library/Logs/funwithdata-nadlan-refresh.log}"
LOCK="${TMPDIR:-/tmp}/funwithdata-nadlan-refresh.lock"

mkdir -p "$(dirname "$LOG")"
# keep the log under about 1 MB: drop the older half when it grows past that
if [ -f "$LOG" ] && [ "$(wc -c <"$LOG")" -gt 1000000 ]; then
  tail -c 500000 "$LOG" >"$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi
exec >>"$LOG" 2>&1

stamp() { date "+%Y-%m-%d %H:%M:%S"; }

# a lock older than 6 hours was left by a run that was killed; clear it
if [ -d "$LOCK" ] && [ -n "$(find "$LOCK" -maxdepth 0 -mmin +360)" ]; then
  echo "$(stamp) removing stale lock $LOCK"
  rmdir "$LOCK"
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "$(stamp) skipped: another refresh is running ($LOCK)"
  exit 0
fi
trap 'rmdir "$LOCK"' EXIT

echo "$(stamp) start: last $DAYS days, $HERE"
cd "$HERE" || exit 1
"$PYTHON" over_deals.py --recent "$DAYS"
status=$?
if [ $status -eq 0 ]; then
  echo "$(stamp) ok"
else
  echo "$(stamp) FAILED (exit $status)"
fi
exit $status
