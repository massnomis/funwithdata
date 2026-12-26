#!/bin/bash
# Run every 3 minutes by nadlan-health.timer / ziondata-health.timer.
# Restarts a site after 3 failed checks in a row, so one slow answer or a
# restart in progress does not cause a loop. Linux (systemd) only.
#
# One invocation checks one thing. Configuration is by environment:
#   NADLAN_UNIT / HEALTH_UNIT   systemd unit to restart (default nadlan.service)
#   NADLAN_HEALTH_URL / HEALTH_URL
#                               URL that must answer HTTP 200
#                               (default http://127.0.0.1:8760/_stcore/health;
#                                set empty for container liveness only)
#   HEALTH_MODE                 unit (default) or container
#   HEALTH_CONTAINER            docker container name (container mode)
#   HEALTH_LIMIT                failed checks before restart (default 3)
#   LOG                         per-check log (default ~/run-logs/nadlan-health.log)
#   ALERT_LOG                   alert events (default ~/run-logs/alerts.log)
#   ALERT_HOOK                  optional executable called on every alert event
#                               (default ~/run-logs/alert-hook.sh; see README)
#
# Alert events (failure / restart / recovery / missing) are appended to
# ALERT_LOG and passed to ALERT_HOOK if it is executable. Only transitions
# alert: first failure, the restart, and recovery — not every 3 minutes.
# To stop something on purpose without alerts: stop the systemd unit
# (inactive units are left alone), or create ~/run-logs/health-paused/<name>
# for a container / any check.
set -u
URL="${HEALTH_URL-${NADLAN_HEALTH_URL:-http://127.0.0.1:8760/_stcore/health}}"
UNIT="${HEALTH_UNIT:-${NADLAN_UNIT:-nadlan.service}}"
MODE="${HEALTH_MODE:-unit}"
CONTAINER="${HEALTH_CONTAINER:-}"
LIMIT="${HEALTH_LIMIT:-3}"
LOG="${LOG:-$HOME/run-logs/nadlan-health.log}"
ALERT_LOG="${ALERT_LOG:-$HOME/run-logs/alerts.log}"
ALERT_HOOK="${ALERT_HOOK:-$HOME/run-logs/alert-hook.sh}"
NAME="${CONTAINER:-$UNIT}"
COUNT="${XDG_RUNTIME_DIR:-/tmp}/$NAME.failures"
ALERTED="${XDG_RUNTIME_DIR:-/tmp}/$NAME.alerted"
PAUSE="$HOME/run-logs/health-paused/$NAME"

mkdir -p "$(dirname "$LOG")" "$(dirname "$ALERT_LOG")"

say() { echo "$(date '+%Y-%m-%d %H:%M:%S') [$NAME] $*" | tee -a "$LOG"; }

alert() { # $1 event, $2 detail — never let alerting break the health check
  local event="$1" detail="$2" now
  now="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "$now ALERT $event unit=$NAME detail=\"$detail\"" >>"$ALERT_LOG" || true
  if [ -x "$ALERT_HOOK" ]; then
    # JSON payload for a phone channel: ALERT_PAYLOAD + stdin, same shape as
    # ops/data_freshness.py. Built by python3 from the environment so detail
    # text can never break the JSON. Empty if python3 is unavailable.
    payload="$(ALERT_EVENT="$event" ALERT_UNIT="$NAME" ALERT_URL="$URL" \
      ALERT_DETAIL="$detail" ALERT_TIME="$now" python3 -c '
import json, os
e = os.environ
print(json.dumps({"event": e["ALERT_EVENT"], "site": e["ALERT_UNIT"],
  "detail": e["ALERT_DETAIL"], "status": e["ALERT_EVENT"], "age_s": None,
  "data_at": None, "url": e["ALERT_URL"],
  "severity": "info" if e["ALERT_EVENT"] == "recovery" else "warning",
  "time": e["ALERT_TIME"], "source": "ziondata-health"}))' 2>/dev/null || true)"
    printf '%s' "$payload" | ALERT_EVENT="$event" ALERT_UNIT="$NAME" ALERT_URL="$URL" \
      ALERT_DETAIL="$detail" ALERT_TIME="$now" ALERT_PAYLOAD="$payload" \
      timeout 10 "$ALERT_HOOK" "$event" "$NAME" "$detail" \
      >>"$HOME/run-logs/alert-hook.log" 2>&1 || true
  fi
}

[ -e "$PAUSE" ] && exit 0 # paused on purpose for maintenance

state=""
if [ "$MODE" = container ]; then
  state="$(docker inspect -f '{{.State.Status}}' "$CONTAINER" 2>/dev/null || echo missing)"
  if [ "$state" = missing ]; then
    # Compose stack down or renamed: alert once, do not try to create it.
    if [ ! -f "$ALERTED" ]; then
      say "container $CONTAINER not found"
      alert missing "container $CONTAINER not found"
      : >"$ALERTED"
    fi
    exit 0
  fi
else
  if [ "$(systemctl --user show -p LoadState --value "$UNIT" 2>/dev/null)" = not-found ]; then
    if [ ! -f "$ALERTED" ]; then
      say "unit $UNIT not found"
      alert missing "unit $UNIT not found"
      : >"$ALERTED"
    fi
    exit 0
  fi
  state="$(systemctl --user is-active "$UNIT")"
  if [ "$state" = inactive ]; then # stopped on purpose: leave it alone
    rm -f "$COUNT" "$ALERTED"
    exit 0
  fi
fi

ok=0
if [ -n "$URL" ]; then
  [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$URL")" = 200 ] && ok=1
elif [ "$state" = running ]; then # container liveness only (no URL to probe)
  ok=1
fi

if [ "$ok" = 1 ]; then
  if [ -f "$COUNT" ] || [ -f "$ALERTED" ]; then
    say "ok again"
    alert recovery "$NAME answering again"
  fi
  rm -f "$COUNT" "$ALERTED"
  exit 0
fi

n=$(($(cat "$COUNT" 2>/dev/null || echo 0) + 1))
echo "$n" >"$COUNT"
say "no answer ($n of $LIMIT), state $state"
[ "$n" -eq 1 ] && alert failure "$NAME not answering (state $state)"
[ "$n" -lt "$LIMIT" ] && exit 0
rm -f "$COUNT"
: >"$ALERTED" # keep the marker so recovery still alerts after a restart
say "restarting $NAME"
alert restart "restarting $NAME after $LIMIT failed checks"
if [ "$MODE" = container ]; then
  if [ "$state" = running ]; then
    docker restart "$CONTAINER" >/dev/null 2>&1 || say "docker restart $CONTAINER failed"
  else
    docker start "$CONTAINER" >/dev/null 2>&1 || say "docker start $CONTAINER failed"
  fi
else
  systemctl --user reset-failed "$UNIT"
  systemctl --user restart "$UNIT"
fi
