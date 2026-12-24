#!/bin/bash
# Run every 3 minutes by nadlan-health.timer. Restarts nadlan.service after 3 failed checks in a row,
# so one slow answer or a restart in progress does not cause a loop. Linux (systemd) only.
set -u
URL="${NADLAN_HEALTH_URL:-http://127.0.0.1:8760/_stcore/health}"
UNIT="${NADLAN_UNIT:-nadlan.service}"
LIMIT=3
LOG="${LOG:-$HOME/run-logs/nadlan-health.log}"
COUNT="${XDG_RUNTIME_DIR:-/tmp}/$UNIT.failures"

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

state="$(systemctl --user is-active "$UNIT")"
if [ "$state" = inactive ]; then # stopped on purpose: leave it alone
  rm -f "$COUNT"
  exit 0
fi
if [ "$(curl -s -m 20 -o /dev/null -w '%{http_code}' "$URL")" = 200 ]; then
  [ -f "$COUNT" ] && say "ok again"
  rm -f "$COUNT"
  exit 0
fi
n=$(($(cat "$COUNT" 2>/dev/null || echo 0) + 1))
echo "$n" >"$COUNT"
say "no answer ($n of $LIMIT), unit $state"
[ "$n" -lt "$LIMIT" ] && exit 0
rm -f "$COUNT"
say "restarting $UNIT"
systemctl --user reset-failed "$UNIT"
systemctl --user restart "$UNIT"
