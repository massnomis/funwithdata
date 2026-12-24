#!/bin/bash
# drift-check.sh — do the installed ziondata/nadlan user units match the repo?
#
# Compares ~/.config/systemd/user/{ziondata,nadlan}* against the repo copies in
# ops/systemd/ and apps/nadlan_prices/ops/systemd/. Reports units missing on
# either side and units whose contents differ. Clinic/leahmass units are
# metadata-only: listed by name and state, contents never read.
#
# A unit that looks secret-bearing (token/password/key in ExecStart or
# Environment, a credential in a URL, or a long token-like string) is reported
# by name only — its contents and diff are never printed — and the exit code
# is 2. Do not commit such a unit; move the secret to a mode-600 env file.
#
# Usage: drift-check.sh [repo-dir]     (default ~/funwithdata)
#        UNIT_DIR=... drift-check.sh   (override installed-units dir, for tests)
# Exit: 0 = no drift, 1 = drift, 2 = secret-bearing unit found.
set -u
REPO="${1:-$HOME/funwithdata}"
UNIT_DIR="${UNIT_DIR:-$HOME/.config/systemd/user}"
REPO_DIRS=("$REPO/ops/systemd" "$REPO/apps/nadlan_prices/ops/systemd")
# Metadata-only, never read contents:
CLINIC_RE='^(leahmass-|ziondata-dash|ziondata-website|ziondata-leahmass-)'
SECRET_RE='(token|password|passwd|secret|api[_-]?key|credential|private[_-]?key|bearer)[A-Za-z0-9_-]*[[:space:]]*=|://[^/@[:space:]]+:[^/@[:space:]]+@'

drift=0
secret=0
ok=0

looks_secret() { # $1 file — key names only, never values
  grep -qiE "$SECRET_RE" "$1" && return 0
  # long token-like strings, ignoring paths and unit/script names
  grep -oE '[A-Za-z0-9+/=_-]{40,}' "$1" \
    | grep -vqE '^/home/|^ziondata-|health_restart|funwithdata' && return 0
  return 1
}

repo_path() { # $1 unit name -> path in repo, or empty
  local d
  for d in "${REPO_DIRS[@]}"; do
    [ -f "$d/$1" ] && { echo "$d/$1"; return; }
  done
}

shopt -s nullglob
installed=("$UNIT_DIR"/ziondata-*.service "$UNIT_DIR"/ziondata-*.timer
           "$UNIT_DIR"/nadlan*.service "$UNIT_DIR"/nadlan*.timer
           "$UNIT_DIR"/leahmass-*.service "$UNIT_DIR"/leahmass-*.timer)
seen=" "

for f in "${installed[@]}"; do
  name="$(basename "$f")"
  seen="$seen$name "
  if [[ "$name" =~ $CLINIC_RE ]]; then
    state="$(systemctl --user is-active "$name" 2>/dev/null || true)"
    [ -n "$state" ] || state=unknown
    echo "CLINIC-METADATA-ONLY $name state=$state (contents not read)"
    continue
  fi
  if looks_secret "$f"; then
    echo "SECRET-BEARING $name (name only; do not commit, contents withheld)"
    secret=1
    continue
  fi
  rp="$(repo_path "$name")"
  if [ -z "$rp" ]; then
    echo "MISSING-IN-REPO $name"
    drift=1
  elif cmp -s "$f" "$rp"; then
    ok=$((ok + 1))
  else
    echo "DIFFERS $name (installed vs $rp)"
    if looks_secret "$rp"; then
      echo "  repo copy also looks secret-bearing; diff withheld"
      secret=1
    else
      diff -u "$rp" "$f" | sed 's/^/  /'
    fi
    drift=1
  fi
done

for d in "${REPO_DIRS[@]}"; do
  for f in "$d"/*.service "$d"/*.timer; do
    name="$(basename "$f")"
    case "$seen" in *" $name "*) ;; *)
      echo "MISSING-INSTALLED $name (in repo $d, not in $UNIT_DIR)"
      drift=1 ;;
    esac
  done
done

echo "ok=$ok drift=$drift secret_flag=$secret"
[ "$secret" = 1 ] && exit 2
[ "$drift" = 1 ] && exit 1
exit 0
