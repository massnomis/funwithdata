#!/usr/bin/env bash
# install-memory-limits.sh — install ONE unit's memory-limit drop-in on the PC.
#
# The drop-ins in ops/systemd-dropins/<unit>.d/memory.conf stage a MemoryMax
# per unit (MemoryHigh at 80%), sized from measurements on 2026-12-26 (see
# the measurement table in ops/README.md). They are deliberately NOT
# installed by copying ops/systemd/* wholesale: roll out one unit at a time,
# restart it in a quiet window, and watch it before the next one. A limit
# that is too tight OOM-kills the site; with Restart= that can become a
# crash loop that trips systemd's start limit and leaves the unit failed,
# so never batch this.
#
# Usage:
#   ops/install-memory-limits.sh <unit>              dry-run: print the plan
#   ops/install-memory-limits.sh --apply <unit>      copy drop-in + daemon-reload
#   ops/install-memory-limits.sh --apply --restart <unit>
#                                                    ... and restart that unit
#
# Dry-run is the default and changes nothing. --restart requires --apply.
# --apply copies the drop-in to
# ~/.config/systemd/user/<unit>.d/memory.conf (an existing different file is
# kept as memory.conf.bak) and runs `systemctl --user daemon-reload`. It does
# NOT restart anything unless --restart is given: the new limits only take
# effect at the unit's next restart, which is the operator's call.
#
# Exactly one unit per run, and only a unit that has a drop-in in this repo
# (the allowlist) and that systemd already knows (`systemctl --user cat`).
# Anything else — clinic/leahmass units included — is refused. The staged
# drop-in is validated before anything is copied: comments, a [Service]
# header and exactly one MemoryHigh= and one MemoryMax= (High < Max) are
# allowed, nothing else, so this script can never install an arbitrary
# directive. A symlinked destination directory or file (or backup), or a
# destination that exists and is not a regular file, is refused rather
# than followed or copied into.
#
# If daemon-reload or the restart fails after the copy, the script says so
# explicitly (partial state, exit 1) instead of dying silently: the drop-in
# is on disk, and the message says what has and has not taken effect.
#
# Rollback: rm ~/.config/systemd/user/<unit>.d/memory.conf
#           systemctl --user daemon-reload   # then restart the unit
#           systemctl --user reset-failed <unit>   # if it crash-looped
#
# Overrides (mainly for tests): SYSTEMD_USER_DIR, SYSTEMCTL_BIN,
# MEMORY_DROPIN_DIR.
# Exit: 0 ok · 1 partial (installed, reload/restart failed) ·
#       2 usage / refused.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DROPIN_DIR="${MEMORY_DROPIN_DIR:-$SCRIPT_DIR/systemd-dropins}"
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

if [ "$restart" -eq 1 ] && [ "$apply" -eq 0 ]; then
  echo "refused: --restart requires --apply (a dry-run restarts nothing)" >&2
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

# Validate the staged drop-in: only MemoryHigh/MemoryMax may be installed.
# Exactly one of each, plain sizes, High < Max; any other directive (an
# ExecStart= smuggled into a memory.conf, say) refuses the whole install.
to_bytes() {
  local n="${1%[KMGT]}" mult=1
  case "$1" in
    *K) mult=1024 ;;
    *M) mult=$((1024 * 1024)) ;;
    *G) mult=$((1024 * 1024 * 1024)) ;;
    *T) mult=$((1024 * 1024 * 1024 * 1024)) ;;
  esac
  echo $((n * mult))
}
high="" max="" section=0
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    ''|'#'*|';'*) ;;
    '[Service]') section=1 ;;
    MemoryHigh=*)
      [ -z "$high" ] || { echo "refused: duplicate MemoryHigh in $src" >&2; exit 2; }
      high="${line#MemoryHigh=}" ;;
    MemoryMax=*)
      [ -z "$max" ] || { echo "refused: duplicate MemoryMax in $src" >&2; exit 2; }
      max="${line#MemoryMax=}" ;;
    *)
      echo "refused: $src contains a line that is not MemoryHigh/MemoryMax: $line" >&2
      exit 2 ;;
  esac
done < "$src"
if [ "$section" -ne 1 ] || [ -z "$high" ] || [ -z "$max" ]; then
  echo "refused: $src must have [Service], one MemoryHigh= and one MemoryMax=" >&2
  exit 2
fi
for v in "$high" "$max"; do
  if ! [[ "$v" =~ ^[0-9]+[KMGT]?$ ]] || [ "$(to_bytes "$v")" -le 0 ]; then
    echo "refused: '$v' in $src is not a plain size like 512M or 3G" >&2
    exit 2
  fi
done
if [ "$(to_bytes "$high")" -ge "$(to_bytes "$max")" ]; then
  echo "refused: MemoryHigh=$high is not below MemoryMax=$max in $src" >&2
  exit 2
fi

# The unit itself must already exist. Installing a drop-in for a unit
# systemd does not know (not copied yet, wrong name) would look like
# success and limit nothing.
if ! "$SYSTEMCTL" --user cat "$unit" >/dev/null 2>&1; then
  echo "refused: '$unit' is not a known user unit" >&2
  echo "         (systemctl --user cat $unit failed; install the unit first)" >&2
  exit 2
fi

dest_dir="$UNIT_DIR/$unit.d"
dest="$dest_dir/memory.conf"

# Never follow a symlink at the destination, and never copy onto a
# non-regular file: `cp src dest` with dest a directory copies *into* it
# and reports success while installing nothing systemd will read.
check_dest() {
  if [ -L "$dest_dir" ]; then
    echo "refused: $dest_dir is a symlink; not following it" >&2; exit 2
  fi
  if [ -e "$dest_dir" ] && [ ! -d "$dest_dir" ]; then
    echo "refused: $dest_dir exists and is not a directory" >&2; exit 2
  fi
  if [ -L "$dest" ]; then
    echo "refused: $dest is a symlink; not following it" >&2; exit 2
  fi
  if [ -e "$dest" ] && [ ! -f "$dest" ]; then
    echo "refused: $dest exists and is not a regular file" >&2; exit 2
  fi
  if [ -L "$dest.bak" ]; then
    echo "refused: $dest.bak is a symlink; not following it" >&2; exit 2
  fi
}
check_dest

echo "unit:    $unit"
echo "         MemoryHigh=$high"
echo "         MemoryMax=$max"
echo "install: $src"
echo "      -> $dest"
echo "then:    $SYSTEMCTL --user daemon-reload"
if [ "$restart" -eq 1 ]; then
  echo "then:    $SYSTEMCTL --user restart $unit"
else
  echo "restart: none (limits apply at the unit's next restart;"
  echo "         pass --apply --restart to restart it now)"
fi

if [ "$apply" -eq 0 ]; then
  echo "dry-run: nothing changed. Re-run with --apply to install."
  exit 0
fi

mkdir -p "$dest_dir"
check_dest
if [ -f "$dest" ] && ! cmp -s "$src" "$dest"; then
  cp "$dest" "$dest.bak"
  echo "kept previous drop-in as $dest.bak"
fi
cp "$src" "$dest"
if ! "$SYSTEMCTL" --user daemon-reload; then
  echo "PARTIAL: drop-in installed at $dest, but daemon-reload FAILED." >&2
  echo "         systemd has not loaded it; the unit still runs unlimited" >&2
  echo "         and must not be restarted expecting the new limits." >&2
  echo "         Fix the reload error, then: $SYSTEMCTL --user daemon-reload" >&2
  echo "         Or roll back: rm $dest" >&2
  exit 1
fi
echo "installed and daemon-reloaded."
if [ "$restart" -eq 1 ]; then
  if ! "$SYSTEMCTL" --user restart "$unit"; then
    echo "PARTIAL: drop-in installed at $dest and daemon-reloaded, but" >&2
    echo "         restarting $unit FAILED. The unit may be down, or still" >&2
    echo "         running without the new limits; check before assuming:" >&2
    echo "           $SYSTEMCTL --user status $unit" >&2
    echo "           journalctl --user -u $unit -n 50" >&2
    echo "         Roll back: rm $dest && $SYSTEMCTL --user daemon-reload" >&2
    echo "         then restart the unit (reset-failed first if it" >&2
    echo "         crash-looped into the start limit)." >&2
    exit 1
  fi
  echo "restarted $unit; watch: systemctl --user status $unit"
  echo "memory now: systemctl --user show $unit -p MemoryCurrent -p MemoryPeak -p MemoryHigh -p MemoryMax"
else
  echo "not restarted. When ready: systemctl --user restart $unit"
fi
