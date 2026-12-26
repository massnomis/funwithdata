#!/usr/bin/env bash
# alert-ntfy.sh — phone alerts via ntfy.sh (free, no account).
# Installed as ~/run-logs/alert-hook.sh by ops/install-alerts.sh; called by
# health_restart.sh, data_freshness.py and ziondata-backup.sh with:
#   $1 event  $2 unit/site  $3 detail   (JSON payload on stdin)
#
# The topic name is the only credential on the public ntfy.sh server: anyone
# who knows it can read and post. It lives ONLY in a mode-600 file on the PC
# ($NTFY_TOPIC_FILE), never in this repo, chat, or logs. This script never
# prints it. Keep alert text free of secrets and personal data.
# Free tier: 250 messages/day per IP — alerts fire on state changes only,
# so normal use is a handful a day. See ops/BACKUP-ALERTS.md.
set -u
cat >/dev/null   # drain JSON payload; args carry what we send

TOPIC_FILE="${NTFY_TOPIC_FILE:-$HOME/.config/ziondata/ntfy-topic}"
SERVER="${NTFY_SERVER:-https://ntfy.sh}"
event="${1:-alert}"; unit="${2:-ziondata}"; detail="${3:-}"

[ -r "$TOPIC_FILE" ] || { echo "ntfy topic file missing: $TOPIC_FILE" >&2; exit 0; }
topic="$(tr -d '[:space:]' < "$TOPIC_FILE")"
[ -n "$topic" ] || { echo "ntfy topic file empty" >&2; exit 0; }

case "$event" in
  failure|missing|backup-failed) priority=5; tags="rotating_light" ;;
  stale)                         priority=4; tags="warning" ;;
  restart)                       priority=3; tags="wrench" ;;
  recovery|backup-ok)            priority=2; tags="white_check_mark" ;;
  *)                             priority=3; tags="bell" ;;
esac

# Title/body are plain text; strip newlines so headers stay valid.
title="ziondata $event $unit"
body="$(printf '%s' "$detail" | tr '\n' ' ' | cut -c1-500)"
[ -n "$body" ] || body="$event $unit"

curl -fsS --max-time 8 \
  -H "Title: $title" -H "Priority: $priority" -H "Tags: $tags" \
  -d "$body" "$SERVER/$topic" >/dev/null \
  || echo "ntfy send failed for event=$event unit=$unit" >&2
exit 0   # a failed alert must never break the checker that called us
