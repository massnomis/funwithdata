#!/bin/bash
# drift-check.sh — do the installed ziondata/nadlan user units match the repos?
#
# Compares ~/.config/systemd/user/{ziondata,nadlan}* against the repo copies in
# ops/systemd/, apps/nadlan_prices/ops/systemd/ and (when present) the
# ziondata-core checkout's ops/systemd/ — the core import timers live there.
# Reports units missing on either side and units whose contents differ.
# Since B7 (2026-12-28) every setting lives in the base unit files: an
# installed <unit>.d/*.conf drop-in, or a repo ops/systemd-dropins/ file, is
# drift. Clinic/leahmass units are metadata-only: listed by name and state,
# contents never read.
#
# Template-only units (in the repo, deliberately not installed) are listed
# and do not count as drift; enabling one is Samuel's call, not this script's.
#
# A unit that looks secret-bearing (token/password/key in ExecStart or
# Environment, a credential in a URL, or a long token-like string) is reported
# by name only — its contents and diff are never printed — and the exit code
# is 2. Do not commit such a unit; move the secret to a mode-600 env file.
# Known non-secrets are not flagged: sha256 image digests, plain
# Environment=NAME=value switches, container names and lowercase paths.
#
# Usage: drift-check.sh [repo-dir]     (default ~/funwithdata)
#        UNIT_DIR=... drift-check.sh   (override installed-units dir, for tests)
#        CORE_REPO=... drift-check.sh  (default /mnt/d/ziondata-core)
# Exit: 0 = no drift, 1 = drift, 2 = secret-bearing unit found.
set -u
REPO="${1:-$HOME/funwithdata}"
UNIT_DIR="${UNIT_DIR:-$HOME/.config/systemd/user}"
CORE_REPO="${CORE_REPO:-/mnt/d/ziondata-core}"
REPO_DIRS=("$REPO/ops/systemd" "$REPO/apps/nadlan_prices/ops/systemd")
[ -d "$CORE_REPO/ops/systemd" ] && REPO_DIRS+=("$CORE_REPO/ops/systemd")
# Metadata-only, never read contents:
CLINIC_RE='^(leahmass-|ziondata-dash|ziondata-website|ziondata-leahmass-)'
SECRET_RE='(token|password|passwd|secret|api[_-]?key|credential|private[_-]?key|bearer)[A-Za-z0-9_-]*[[:space:]]*=|://[^/@[:space:]]+:[^/@[:space:]]+@'
# In the repo on purpose, not installed until Samuel says so:
TEMPLATE_ONLY=" ziondata-deps-audit.service ziondata-deps-audit.timer "

drift=0
secret=0
ok=0

looks_secret() { # $1 file — key names only, never values
  grep -qiE "$SECRET_RE" "$1" && return 0
  # Long token-like strings, after removing known non-secrets: sha256
  # digests, Environment= switches (secret-named ones already caught
  # above), container names, and lowercase paths / unit names.
  sed -E \
    -e 's/sha256:[0-9a-f]{64}//g' \
    -e 's/Environment=[A-Z][A-Z0-9_]*=[A-Za-z0-9_.\/-]+//g' \
    -e 's/HEALTH_CONTAINER=ziondata-[a-z0-9-]+//g' \
    "$1" \
    | grep -oE '[A-Za-z0-9+/=_-]{40,}' \
    | grep -vE '^/home/|^ziondata-|health_restart|funwithdata' \
    | grep -vE '^[a-z0-9._-]+(/[a-z0-9._-]+)+$' \
    | grep -q . && return 0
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
    case "$seen" in *" $name "*) continue ;; esac
    case "$TEMPLATE_ONLY" in *" $name "*)
      echo "TEMPLATE-ONLY $name (in repo $d, deliberately not installed)"
      continue ;;
    esac
    echo "MISSING-INSTALLED $name (in repo $d, not in $UNIT_DIR)"
    drift=1
  done
done

# B7: no drop-ins anywhere. Settings live in the base unit files.
for d in "$UNIT_DIR"/ziondata-*.service.d "$UNIT_DIR"/nadlan*.service.d; do
  [ -d "$d" ] || continue
  unit="$(basename "$d" .d)"
  [[ "$unit" =~ $CLINIC_RE ]] && continue
  for f in "$d"/*.conf; do
    [ -e "$f" ] || continue
    echo "DROPIN $unit/$(basename "$f") (fold it into the base unit file)"
    drift=1
  done
done
if [ -d "$REPO/ops/systemd-dropins" ]; then
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    echo "REPO-DROPIN ${f#"$REPO"/} (fold it into the base unit file)"
    drift=1
  done <<EOF
$(find "$REPO/ops/systemd-dropins" -type f | sort)
EOF
fi

echo "ok=$ok drift=$drift secret_flag=$secret"
[ "$secret" = 1 ] && exit 2
[ "$drift" = 1 ] && exit 1
exit 0
