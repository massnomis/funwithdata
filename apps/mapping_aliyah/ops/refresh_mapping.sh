#!/bin/bash
# Weekly refresh of Mapping Aliyah's fast-moving datasets:
#   planning.json           iplan XPLAN (CC BY; Israeli IP only => PC)
#   education_dira_air.json education + Dira BeHanacha + air-station list
#                           (data.gov.il default terms)
# Run by ops/systemd/ziondata-mapping-refresh.{service,timer}
# (Mon 05:47 Asia/Jerusalem). Pattern: nadlan refresh (log, lock,
# ok/FAILED) + ziondata-backup (flock, FAILED marker, alerts.log).
#
# Safety properties:
#   - Builders write only to staging (fresh caches every run); the live
#     runtime overlay file is replaced atomically (mv within one
#     filesystem) only after shape + delta + licence guards pass.
#     A bad fetch never overwrites last-good data.
#   - Nothing is written into the git checkout, so ops/deploy.sh's
#     clean-tree refusal can never be triggered by a refresh.
#   - mapdata prefers ~/run-data/mapping-aliyah/extra/<file> over the
#     shipped data/extra/<file> when present and shape-valid.
#   - The mapping unit is restarted only if a file actually changed
#     (canonical compare ignoring pull/generated dates), because
#     mapdata caches extra data for the life of the process.
#     deploy.sh is NOT used: it fast-forwards main, which would deploy
#     unrelated code unattended.
#   - Health gate after restart; on failure, previous files are restored
#     (or a first-publish overlay removed) and the unit restarted again.
#     Failure leaves a FAILED marker, an alerts.log line, a non-zero
#     exit, and last-good data serving. status.json records attempts.
# Env overrides (tests/manual runs): MAPPING_REFRESH_REPO,
# MAPPING_REFRESH_BASE, MAPPING_REFRESH_LOG_DIR, PYTHON, SYSTEMCTL,
# MAPPING_REFRESH_UNIT, MAPPING_REFRESH_HEALTH_URL.
set -uo pipefail

REPO="${MAPPING_REFRESH_REPO:-$HOME/funwithdata}"
APP="$REPO/apps/mapping_aliyah"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
BASE="${MAPPING_REFRESH_BASE:-$HOME/run-data/mapping-aliyah}"
STAGING="$BASE/staging"
RUNTIME="$BASE/extra"
PREVIOUS="$BASE/previous"
STATUS="$BASE/status.json"
LOG_DIR="${MAPPING_REFRESH_LOG_DIR:-$HOME/run-logs}"
LOG="$LOG_DIR/mapping-refresh.log"
FAILED_MARKER="$LOG_DIR/mapping-refresh-FAILED"
ALERTS_LOG="$LOG_DIR/alerts.log"
ALERT_HOOK="$LOG_DIR/alert-hook.sh"
UNIT="${MAPPING_REFRESH_UNIT:-ziondata-mapping-aliyah.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_URL="${MAPPING_REFRESH_HEALTH_URL:-http://127.0.0.1:8740/_stcore/health}"
FILES="planning.json education_dira_air.json"

mkdir -p "$STAGING" "$RUNTIME" "$PREVIOUS" "$LOG_DIR"
stamp() { date "+%Y-%m-%d %H:%M:%S %Z"; }

if [ "${1:-}" != "--check-staged" ]; then
  exec 9>"$BASE/.refresh.lock" || { echo "$(stamp) cannot open lock"; exit 1; }
  if ! flock -n 9; then
    echo "$(stamp) skipped: another mapping refresh is running"
    exit 0
  fi
  # keep the log under about 1 MB (nadlan refresh pattern); under the
  # lock so two runs cannot truncate each other's log
  if [ -f "$LOG" ] && [ "$(wc -c <"$LOG")" -gt 1000000 ]; then
    tail -c 500000 "$LOG" >"$LOG.tmp.$$" && mv "$LOG.tmp.$$" "$LOG"
  fi
  exec >>"$LOG" 2>&1
fi

alert() { # $1 event, $2 detail — never let alerting break the refresh
  echo "$(stamp) ALERT $1 unit=mapping-refresh detail=\"$2\"" >>"$ALERTS_LOG" || true
  if [ -x "$ALERT_HOOK" ]; then
    ALERT_EVENT="$1" ALERT_UNIT="mapping-refresh" ALERT_DETAIL="$2" \
      timeout 10 "$ALERT_HOOK" "$1" "mapping-refresh" "$2" \
      >>"$LOG_DIR/alert-hook.log" 2>&1 || true
  fi
}

# Canonical compare + delta guards, staged vs currently-served runtime
# file (or shipped file on first run). Exit 0 = publish, 3 = unchanged,
# 1 = guard refusal. Pull/generated dates are excluded from the compare
# so a no-change week does not churn the file or restart the site; the
# served vintage label then stays the date the data actually changed,
# and status.json records the last successful check separately.
check_staged() { # $1 file name
  "$PYTHON" - "$STAGING/$1" "$RUNTIME/$1" "$APP/data/extra/$1" <<'PY'
import json, sys
from pathlib import Path
staged_p, runtime_p, shipped_p = map(Path, sys.argv[1:4])
new = json.loads(staged_p.read_text(encoding="utf-8"))
old_p = runtime_p if runtime_p.exists() else shipped_p
old = json.loads(old_p.read_text(encoding="utf-8"))

def canon(d):
    d = json.loads(json.dumps(d))
    meta = d.get("meta") or {}
    for k in ("generated", "built"):
        meta.pop(k, None)
    for s in meta.get("sources") or []:
        s.pop("pull_date", None)
    return json.dumps(d, sort_keys=True, ensure_ascii=False)

def fail(msg):
    print(f"guard refusal: {msg}"); sys.exit(1)

if staged_p.name == "planning.json":
    licence = (new["meta"].get("source") or {}).get("licence_id")
    if licence != "cc-by":
        fail(f"planning licence changed to {licence!r} — human review needed")
    nc, oc = new["meta"]["coverage"], old["meta"]["coverage"]
    # XPLAN only grows; a shrink means a partial/WAF-truncated pull.
    if nc["plans_total"] < 0.98 * oc["plans_total"]:
        fail(f"plans_total {oc['plans_total']} -> {nc['plans_total']}")
    if nc["towns_with_plans"] < 0.9 * oc["towns_with_plans"]:
        fail(f"towns_with_plans {oc['towns_with_plans']} -> {nc['towns_with_plans']}")
    res = sum(1 for t in new["towns"].values()
              if t.get("residential_designation_plans"))
    if res < 500:  # --designations forgotten / designation query broke
        fail(f"residential_designation towns collapsed to {res}")
else:
    ns, os_ = new["meta"]["stats"], old["meta"]["stats"]
    # Dira is a historical append-only record: never shrink.
    if ns["dira_lotteries_joined"] < os_["dira_lotteries_joined"]:
        fail(f"dira lotteries {os_['dira_lotteries_joined']} -> "
             f"{ns['dira_lotteries_joined']}")
    if not 0.9 * os_["education"]["joined_rows"] <= \
            ns["education"]["joined_rows"] <= 1.1 * os_["education"]["joined_rows"]:
        fail(f"education joined {os_['education']['joined_rows']} -> "
             f"{ns['education']['joined_rows']}")
    if ns["air_stations"] < 0.9 * os_["air_stations"]:
        fail(f"air stations {os_['air_stations']} -> {ns['air_stations']}")
    # Licence re-check: publish only under the terms cleared in wave 2.
    for s in new["meta"]["sources"]:
        if s.get("ckan_license_id") not in (None, "", "notspecified"):
            fail(f"licence changed for {s.get('id')}: "
                 f"{s.get('ckan_license_id')!r} — human review needed")

print("unchanged" if canon(new) == canon(old) else "changed")
sys.exit(3 if canon(new) == canon(old) else 0)
PY
}

health_gate() {
  local i
  for i in $(seq 1 12); do
    if [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$HEALTH_URL")" = 200 ] \
       && [ "$(curl -s -m 10 "$HEALTH_URL")" = "ok" ]; then
      echo "$(stamp) health ok (attempt $i/12)"; return 0
    fi
    sleep 5
  done
  echo "$(stamp) health FAILED after 12 attempts: $HEALTH_URL"; return 1
}


# Test/manual guard check without building, publishing or restarting:
#   refresh_mapping.sh --check-staged planning.json
# Exit 0 = would publish, 3 = unchanged, 1 = guard refusal.
if [ "${1:-}" = "--check-staged" ]; then
  check_staged "${2:?usage: --check-staged <file>}"
  exit $?
fi

echo "$(stamp) start: staging=$STAGING runtime=$RUNTIME"
failures=0
changed=0
published=""

# --- build into staging (fresh caches: never reuse last week's pages) ---
rm -rf "$STAGING/planning-cache" "$STAGING/education-cache"
if MAPPING_PLANNING_CACHE="$STAGING/planning-cache" \
     "$PYTHON" "$APP/tools/build_planning.py" --designations \
       --out "$STAGING/planning.json"; then
  echo "$(stamp) planning build ok"
else
  echo "$(stamp) planning build FAILED (last-good kept)"; failures=1
  rm -f "$STAGING/planning.json"
fi
# Fresh staging cache via env, so no run reuses last week's pages and
# nothing is written into the checkout.
if MAPPING_EDUCATION_CACHE="$STAGING/education-cache" \
     "$PYTHON" "$APP/tools/build_education_dira_air.py" --refresh \
       --out "$STAGING/education_dira_air.json"; then
  echo "$(stamp) education/dira/air build ok"
else
  echo "$(stamp) education/dira/air build FAILED (last-good kept)"; failures=1
  rm -f "$STAGING/education_dira_air.json"
fi

# --- publish what passed, atomically; keep previous for rollback ---
for f in $FILES; do
  [ -f "$STAGING/$f" ] || continue
  check_staged "$f"; rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "$(stamp) $f unchanged; not publishing, no restart for it"
  elif [ "$rc" -eq 0 ]; then
    if [ -f "$RUNTIME/$f" ]; then
      cp -p "$RUNTIME/$f" "$PREVIOUS/$f" || {
        echo "$(stamp) $f publish FAILED copying previous (last-good kept)"
        failures=1; continue; }
    else
      rm -f "$PREVIOUS/$f"  # first publish: rollback removes the overlay
    fi
    if mv "$STAGING/$f" "$RUNTIME/$f.tmp.$$" \
       && mv "$RUNTIME/$f.tmp.$$" "$RUNTIME/$f"; then
      echo "$(stamp) $f published to $RUNTIME/$f"; changed=1
      published="$published $f"
    else
      echo "$(stamp) $f publish FAILED (last-good kept)"; failures=1
      rm -f "$RUNTIME/$f.tmp.$$"
    fi
  else
    echo "$(stamp) $f refused by delta/licence guard (last-good kept)"
    failures=1
  fi
done

# --- restart only if something changed (process caches extra data) ---
if [ "$changed" -eq 1 ]; then
  echo "$(stamp) restarting $UNIT to load new data"
  if "$SYSTEMCTL" --user restart "$UNIT" && health_gate; then
    echo "$(stamp) restart ok"
  else
    echo "$(stamp) restart/health FAILED; restoring previous files"
    for f in $published; do
      if [ -f "$PREVIOUS/$f" ]; then
        cp -p "$PREVIOUS/$f" "$RUNTIME/$f.tmp.$$" \
          && mv "$RUNTIME/$f.tmp.$$" "$RUNTIME/$f" \
          || echo "$(stamp) ROLLBACK RESTORE FAILED for $f"
      else
        rm -f "$RUNTIME/$f"  # no previous overlay: back to shipped file
      fi
    done
    "$SYSTEMCTL" --user restart "$UNIT" && health_gate \
      || echo "$(stamp) ROLLBACK ALSO UNHEALTHY — see ops/runbooks/site-down.md"
    failures=1
  fi
fi

# --- status + failure honesty ---
if ! "$PYTHON" - "$STATUS" "$failures" "$changed" <<'PY'
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
p = Path(sys.argv[1])
try:
    old = json.loads(p.read_text()) if p.exists() else {}
except ValueError:
    old = {}  # corrupt status must not fail every future run
if not isinstance(old, dict):
    old = {}
now = datetime.now(ZoneInfo("Asia/Jerusalem")).isoformat(timespec="seconds")
old["last_attempt"] = now
if sys.argv[2] == "0":
    old["last_success"] = now
    old["last_changed"] = now if sys.argv[3] == "1" else old.get("last_changed")
old["last_result"] = "ok" if sys.argv[2] == "0" else "FAILED"
tmp = p.with_suffix(".tmp")
tmp.write_text(json.dumps(old, indent=1), encoding="utf-8")
tmp.replace(p)
PY
then
  echo "$(stamp) status.json write FAILED"
  failures=1
fi

if [ "$failures" -eq 0 ]; then
  rm -f "$FAILED_MARKER"
  echo "$(stamp) ok (changed=$changed)"
  exit 0
fi
: >"$FAILED_MARKER"
alert stale "mapping refresh FAILED; last-good XPLAN/education/Dira data still serving; see mapping-refresh.log in the run-logs dir"
echo "$(stamp) FAILED"
exit 1
