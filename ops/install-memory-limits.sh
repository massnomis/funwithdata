#!/usr/bin/env bash
# install-memory-limits.sh — install ONE unit's memory-limit drop-in on the PC.
#
# The drop-ins in ops/systemd-dropins/<unit>.d/memory.conf stage a MemoryMax
# per unit (MemoryHigh at 80%), sized from measurements on 2026-12-26. They
# are deliberately NOT installed by copying ops/systemd/* wholesale: roll out
# one unit at a time, restart it in a quiet window, and watch it before the
# next one. A limit that is too tight OOM-kills the site (its Restart= brings
# it back, but visitors see a blip), so never batch this.
#
# Usage:
#   ops/install-memory-limits.sh <unit>              dry-run: print the plan
#   ops/install-memory-limits.sh --apply <unit>      copy drop-in + daemon-reload
#   ops/install-memory-limits.sh --apply --restart <unit>
#                                                    ... and restart that unit
#
# Dry-run is the default and changes nothing. --apply copies the drop-in to
# ~/.config/systemd/user/<unit>.d/memory.conf (an existing different file is
# kept as memory.conf.bak) and runs `systemctl --user daemon-reload`. It does
# NOT restart anything unless --restart is given: the new limits only take
# effect at the unit's next restart, which is the operator's call.
#
# Exactly one unit per run, and only a unit that has a drop-in in this repo
# (the allowlist). Anything else — clinic/leahmass units included — is refused.
#
# Rollback: rm ~/.config/systemd/user/<unit>.d/memory.conf
#           systemctl --user daemon-reload   # then restart the unit
#
# Overrides (mainly for tests): SYSTEMD_USER_DIR, SYSTEMCTL_BIN.
# Exit: 0 ok · 2 usage / refused unit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DROPIN_DIR="$SCRIPT_DIR/systemd-dropins"
UNIT_DIR="${SYSTEMD_USER_DIR:-$HOME/.config/systemd/user}"
SYSTEMCTL="${SYSTEMCTL_BIN:-systemctl}"

apply=0
restart=0
unit=""
for arg in "$@"; do
  case "$arg" in
    --apply) apply=1 ;;
    --restart) restart=1 ;;
    --dry-run) apply=0 ;;
    -*) echo "unknown flag: $arg" >&2; exit 2 ;;
    *)
      if [ -n "$unit" ]; then
        echo "exactly one unit per run (got '$unit' and '$arg')" >&2
        exit 2
      fi
      unit="$arg"
      ;;
  esac
done

if [ -z "$unit" ]; then
  echo "usage: $0 [--apply] [--restart] <unit>" >&2
  echo "units with a drop-in:" >&2
  for d in "$DROPIN_DIR"/*.service.d; do
    [ -d "$d" ] && echo "  $(basename "$d" .d)" >&2
  done
  exit 2
fi

# Allowlist: the unit must be a plain <name>.service with a drop-in here.
# This also refuses path traversal and every clinic/leahmass unit.
case "$unit" in
  */*|*..*|*.service.d)
    echo "refused: '$unit' is not a plain unit name" >&2; exit 2 ;;
esac
src="$DROPIN_DIR/$unit.d/memory.conf"
if [ ! -f "$src" ]; then
  echo "refused: no memory drop-in for '$unit' in ops/systemd-dropins/" >&2
  exit 2
fi

dest_dir="$UNIT_DIR/$unit.d"
dest="$dest_dir/memory.conf"

echo "unit:    $unit"
grep -E '^Memory(High|Max)=' "$src" | sed 's/^/         /'
echo "install: $src"
echo "      -> $dest"
echo "then:    $SYSTEMCTL --user daemon-reload"
if [ "$restart" -eq 1 ]; then
  echo "then:    $SYSTEMCTL --user restart $unit"
else
  echo "restart: none (limits apply at the unit's next restart;"
  echo "         pass --restart to restart it now)"
fi

if [ "$apply" -eq 0 ]; then
  echo "dry-run: nothing changed. Re-run with --apply to install."
  exit 0
fi

mkdir -p "$dest_dir"
if [ -f "$dest" ] && ! cmp -s "$src" "$dest"; then
  cp "$dest" "$dest.bak"
  echo "kept previous drop-in as $dest.bak"
fi
cp "$src" "$dest"
"$SYSTEMCTL" --user daemon-reload
echo "installed and daemon-reloaded."
if [ "$restart" -eq 1 ]; then
  "$SYSTEMCTL" --user restart "$unit"
  echo "restarted $unit; watch: systemctl --user status $unit"
  echo "memory now: systemctl --user show $unit -p MemoryCurrent -p MemoryHigh -p MemoryMax"
else
  echo "not restarted. When ready: systemctl --user restart $unit"
fi
