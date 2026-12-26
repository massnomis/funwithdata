#!/usr/bin/env bash
# install-alerts.sh — one-time PC setup for ntfy phone alerts (WSL).
# Generates a long random topic ON THE PC into a mode-600 file, installs
# ops/alert-ntfy.sh as ~/run-logs/alert-hook.sh, and sends a test alert.
# The topic is printed ONLY here, on the PC terminal, so the owner can
# subscribe in the ntfy app; it must not be copied into chat or the repo.
# Re-running keeps the existing topic (no surprise resubscribe).
set -eu
cd "$(dirname "$0")/.."
TOPIC_FILE="${NTFY_TOPIC_FILE:-$HOME/.config/ziondata/ntfy-topic}"
mkdir -p "$(dirname "$TOPIC_FILE")" "$HOME/run-logs"
if [ ! -s "$TOPIC_FILE" ]; then
  umask 077
  printf 'ziondata-%s\n' "$(openssl rand -hex 16)" > "$TOPIC_FILE"
  echo "generated new ntfy topic"
fi
chmod 600 "$TOPIC_FILE"
install -m 755 ops/alert-ntfy.sh "$HOME/run-logs/alert-hook.sh"
echo "installed ~/run-logs/alert-hook.sh"
echo
echo "Subscribe in the ntfy app (server ntfy.sh) to this topic:"
cat "$TOPIC_FILE"
echo
echo "Sending a test alert..."
"$HOME/run-logs/alert-hook.sh" test ziondata "Test alert: phone alerts are wired. Nothing is down." </dev/null
echo "done — check your phone."
