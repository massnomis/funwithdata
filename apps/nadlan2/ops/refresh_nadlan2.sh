#!/bin/bash
# Weekly refresh of the nadlan2 snapshot (Samuel, 2026-12-31).
# Run by ops/systemd/ziondata-nadlan2-refresh.{service,timer}
# (Mon 06:17 Asia/Jerusalem, after the daily 05:15 nadlan deal refresh
# and the 05:47 mapping refresh). Pattern: refresh_mapping.sh.
#
# What it does, in order:
#   1. Asks over.org.il for the Tax Authority archive schema row total.
#      Unchanged since the last successful build (and no --force):
#      log it, record the check in status.json, exit 0. The archive is
#      ~520 MB; a frozen source must not be re-downloaded weekly.
#   2. Changed: rebuild in staging under ~/run-data/nadlan2/staging —
#      pipeline.build --fetch (archive + CBS), build_hedonic from the
#      daily-refreshed deal database, then every nadlan2 builder in
#      runbook order, then the index.html shell headline from the new
#      meta/national (provenance contract). The valuation coefficients
#      are NOT refit here: tools/fit_valuation.py is superseded by the
#      legal pipeline outside this repo; the shipped valuation.json is
#      carried over unchanged.
#   3. Guards: deals_through never goes backwards, towns/clean-sales do
#      not shrink materially, quarters/meta cut-offs agree. A refusal
#      keeps last-good data serving and fails loudly.
#   4. Publish by directory swap into ~/run-data/nadlan2/{index.html,
#      data/} (serve.py prefers the overlay; nothing is written into
#      the git checkout, so deploy.sh's clean-tree check never trips),
#      restart only ziondata-nadlan2, health-gate /api/health on the
#      new deals_through; rollback to the previous overlay on failure.
# Failure leaves ~/run-logs/nadlan2-refresh-FAILED, an alerts.log line
# (+ alert hook), a non-zero exit and last-good data. No notification
# is sent by this script itself beyond the shared alert hook, whose
# Shabbat/night holding is the ops layer's job, not this script's.
# Env overrides (tests/manual): NADLAN2_REFRESH_REPO, _BASE, _LOG_DIR,
# PYTHON, SYSTEMCTL, NADLAN2_REFRESH_UNIT, _HEALTH_URL, _SCHEMA_URL.
set -uo pipefail

REPO="${NADLAN2_REFRESH_REPO:-$HOME/funwithdata}"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
BASE="${NADLAN2_REFRESH_BASE:-$HOME/run-data/nadlan2}"
STAGING="$BASE/staging"
OVERLAY="$BASE"            # serve.py overlay root: index.html + data/
PREVIOUS="$BASE/previous"
STATUS="$BASE/status.json"
LOG_DIR="${NADLAN2_REFRESH_LOG_DIR:-$HOME/run-logs}"
LOG="$LOG_DIR/nadlan2-refresh.log"
FAILED_MARKER="$LOG_DIR/nadlan2-refresh-FAILED"
ALERTS_LOG="$LOG_DIR/alerts.log"
ALERT_HOOK="$LOG_DIR/alert-hook.sh"
UNIT="${NADLAN2_REFRESH_UNIT:-ziondata-nadlan2.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_URL="${NADLAN2_REFRESH_HEALTH_URL:-http://127.0.0.1:8785/api/health}"
SCHEMA_URL="${NADLAN2_REFRESH_SCHEMA_URL:-https://www.over.org.il/api/append/fd06f5ae-8a4f-4120-b275-8a514ad23499/schema}"
DB="$REPO/apps/nadlan_prices/data/nadlan.sqlite"
FORCE=0; [ "${1:-}" = "--force" ] && FORCE=1

mkdir -p "$BASE" "$LOG_DIR"
stamp() { date "+%Y-%m-%d %H:%M:%S %Z"; }

exec 9>"$BASE/.refresh.lock" || { echo "$(stamp) cannot open lock"; exit 1; }
if ! flock -n 9; then echo "$(stamp) skipped: another nadlan2 refresh is running"; exit 0; fi
if [ -f "$LOG" ] && [ "$(wc -c <"$LOG")" -gt 1000000 ]; then
  tail -c 500000 "$LOG" >"$LOG.tmp.$$" && mv "$LOG.tmp.$$" "$LOG"
fi
exec >>"$LOG" 2>&1

alert() {
  echo "$(stamp) ALERT $1 unit=nadlan2-refresh detail=\"$2\"" >>"$ALERTS_LOG" || true
  if [ -x "$ALERT_HOOK" ]; then
    ALERT_EVENT="$1" ALERT_UNIT="nadlan2-refresh" ALERT_DETAIL="$2" \
      timeout 10 "$ALERT_HOOK" "$1" "nadlan2-refresh" "$2" \
      >>"$LOG_DIR/alert-hook.log" 2>&1 || true
  fi
}

write_status() { # $1 result ok|FAILED  $2 changed 0|1  $3 archive_total  $4 deals_through
  "$PYTHON" - "$STATUS" "$1" "$2" "$3" "$4" <<'PY' || echo "$(stamp) status.json write FAILED"
import json, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
p = Path(sys.argv[1])
try:
    old = json.loads(p.read_text()) if p.exists() else {}
except ValueError:
    old = {}
if not isinstance(old, dict):
    old = {}
now = datetime.now(ZoneInfo("Asia/Jerusalem")).isoformat(timespec="seconds")
old["last_attempt"] = now
old["last_result"] = sys.argv[2]
if sys.argv[2] == "ok":
    old["last_success"] = now
    if sys.argv[3] == "1":
        old["last_changed"] = now
    if sys.argv[4]:
        old["archive_total"] = int(sys.argv[4])
    if sys.argv[5]:
        old["deals_through"] = sys.argv[5]
tmp = p.with_suffix(".tmp")
tmp.write_text(json.dumps(old, indent=1), encoding="utf-8")
tmp.replace(p)
PY
}

fail() { # $1 detail — last-good keeps serving; make it impossible to miss
  echo "$(stamp) FAILED: $1"
  write_status FAILED 0 "" ""
  : >"$FAILED_MARKER"
  alert stale "nadlan2 weekly refresh FAILED ($1); last-good snapshot still serving; see nadlan2-refresh.log"
  exit 1
}

served_meta() { # overlay meta if published, else the committed snapshot
  if [ -f "$OVERLAY/data/meta.json" ]; then echo "$OVERLAY/data/meta.json";
  else echo "$REPO/apps/nadlan2/data/meta.json"; fi
}

echo "$(stamp) start (force=$FORCE)"
BEFORE="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["deals_through"])' "$(served_meta)")" \
  || fail "cannot read served meta.json"
echo "$(stamp) deals_through before: $BEFORE"

# --- 1. source gate: schema total vs last build -------------------------
TOTAL="$("$PYTHON" - "$SCHEMA_URL" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={"User-Agent": "funwithdata-israel-real-estate/1.0 (open-data audit)"})
with urllib.request.urlopen(req, timeout=60) as r:
    total = json.load(r).get("total")
if not isinstance(total, int) or total <= 0:
    raise SystemExit("schema carried no row total")
print(total)
PY
)" || fail "archive schema check failed"
LAST_TOTAL="$("$PYTHON" - "$STATUS" "$REPO/apps/nadlan_prices/history_data/audit.json" <<'PY'
import json, sys
from pathlib import Path
status, audit = Path(sys.argv[1]), Path(sys.argv[2])
try:
    print(json.loads(status.read_text())["archive_total"]); raise SystemExit
except Exception:
    pass
try:
    print(json.loads(audit.read_text())["rows"]["schema_total"])
except Exception:
    print("")
PY
)"
echo "$(stamp) archive schema total: $TOTAL (last build: ${LAST_TOTAL:-unknown})"
if [ "$FORCE" -eq 0 ] && [ -n "$LAST_TOTAL" ] && [ "$TOTAL" = "$LAST_TOTAL" ]; then
  echo "$(stamp) source unchanged; no download, no rebuild. deals_through stays $BEFORE"
  write_status ok 0 "$TOTAL" "$BEFORE"
  rm -f "$FAILED_MARKER"
  echo "$(stamp) ok (changed=0)"
  exit 0
fi
if [ -n "$LAST_TOTAL" ] && [ "$TOTAL" -lt "$LAST_TOTAL" ]; then
  fail "archive total shrank $LAST_TOTAL -> $TOTAL; refusing"
fi

# --- 2. rebuild in staging ----------------------------------------------
echo "$(stamp) rebuilding in staging"
# Keep the downloaded archive cache across staging rebuilds: a retry
# after a late-step failure must not re-download ~520 MB.
if [ -d "$STAGING/apps/nadlan_prices/.cache" ]; then
  rm -rf "$BASE/archive-cache"
  mv "$STAGING/apps/nadlan_prices/.cache" "$BASE/archive-cache"
fi
rm -rf "$STAGING"
mkdir -p "$STAGING/apps"
rsync -a --exclude '__pycache__' "$REPO/apps/nadlan2/" "$STAGING/apps/nadlan2/" \
  || fail "staging copy of nadlan2 failed"
rsync -a --exclude '__pycache__' --exclude '.cache' \
  --exclude 'data/nadlan*.sqlite*' --exclude 'data/over_deals_csv' \
  "$REPO/apps/nadlan_prices/" "$STAGING/apps/nadlan_prices/" \
  || fail "staging copy of nadlan_prices failed"

step() { echo "$(stamp) step: $*"; "$@" || fail "step failed: $*"; }
if [ -d "$BASE/archive-cache" ]; then
  mv "$BASE/archive-cache" "$STAGING/apps/nadlan_prices/.cache"
fi
cd "$STAGING/apps/nadlan_prices" || fail "staging cd failed"
# Reuse the cached archive when it already matches the schema total
# (forced rerun / retry); a grown archive always re-downloads.
FETCH=--fetch
if [ -f .cache/archive.csv ] && "$PYTHON" - "$TOTAL" <<'PYEOF'
import json, sys
from pathlib import Path
try:
    entries = json.loads(Path(".cache/manifest.json").read_text())
    total = [e for e in entries if e.get("source") == "over.org.il archive"][-1].get("schema_total_rows")
except Exception:
    total = None
sys.exit(0 if total == int(sys.argv[1]) else 1)
PYEOF
then FETCH=""; echo "$(stamp) cached archive matches schema total; skipping download"; fi
step "$PYTHON" -m pipeline.build $FETCH
step "$PYTHON" build_hedonic.py --db "$DB"
cd "$STAGING" || fail "staging cd failed"
export NADLAN_DB="$DB" NADLAN_PRICES="$STAGING/apps/nadlan_prices"
step "$PYTHON" apps/nadlan2/tools/build_data.py
step "$PYTHON" apps/nadlan2/tools/build_rooms.py
step "$PYTHON" apps/nadlan2/tools/build_quarters.py
step "$PYTHON" apps/nadlan2/tools/build_extras.py
step "$PYTHON" apps/nadlan2/tools/build_parcels.py
step "$PYTHON" apps/nadlan2/tools/build_comps.py
step "$PYTHON" apps/nadlan2/tools/build_streets.py
step "$PYTHON" apps/nadlan2/tools/build_amenities.py
# Valuation coefficients: shipped file carried over, never refit here.
cp -p "$REPO/apps/nadlan2/data/valuation.json" "$STAGING/apps/nadlan2/data/valuation.json" \
  || fail "valuation.json carry-over failed"

# Shell headline from the new data (provenance contract, both blocks).
"$PYTHON" - "$STAGING/apps/nadlan2" <<'PY' || fail "shell headline update failed"
import json, re, sys
from pathlib import Path
site = Path(sys.argv[1])
meta = json.loads((site / "data/meta.json").read_text(encoding="utf-8"))
national = json.loads((site / "data/national.json").read_text(encoding="utf-8"))["series"]
row = next(r for r in national if r["year"] == meta["latest_full_year"])
shell = (site / "index.html").read_text(encoding="utf-8")
fmt = lambda n: f"{n:,}"
shell, n1 = re.subn(r"median ₪[\d,]+ per m² in \d{4}",
                    f"median ₪{fmt(row['median_ppm'])} per m² in {row['year']}", shell)
shell, n2 = re.subn(r"from [\d,]+ clean home sales",
                    f"from {fmt(row['clean_sales'])} clean home sales", shell)
shell, n3 = re.subn(r"across [\d,]+ towns with a figure",
                    f"across {fmt(meta['towns_reliable_full_year'])} towns with a figure", shell)
shell, n4 = re.subn(r"deal records to \d{4}-\d{2}-\d{2}",
                    f"deal records to {meta['deals_through']}", shell)
if (n1, n2, n3, n4) != (2, 1, 1, 2):
    raise SystemExit(f"headline replacements {(n1, n2, n3, n4)} != (2, 1, 1, 2)")
(site / "index.html").write_text(shell, encoding="utf-8")
print(f"shell headline: median ₪{fmt(row['median_ppm'])} in {row['year']}, "
      f"{fmt(row['clean_sales'])} clean sales, deals to {meta['deals_through']}")
PY

# --- 3. guards ------------------------------------------------------------
AFTER="$("$PYTHON" - "$STAGING/apps/nadlan2/data" "$(served_meta)" <<'PY'
import json, sys
from pathlib import Path
data, old_meta_p = Path(sys.argv[1]), Path(sys.argv[2])
meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
old = json.loads(old_meta_p.read_text(encoding="utf-8"))
def fail(m):
    print(f"guard refusal: {m}"); sys.exit(1)
if not meta.get("deals_through"):
    fail("staged meta has no deals_through")
if meta["deals_through"] < old["deals_through"]:
    fail(f"deals_through went backwards {old['deals_through']} -> {meta['deals_through']}")
if meta["towns_with_prices"] < 900 or meta["towns_with_prices"] < 0.95 * old["towns_with_prices"]:
    fail(f"towns_with_prices {old['towns_with_prices']} -> {meta['towns_with_prices']}")
towns = json.loads((data / "towns.json").read_text(encoding="utf-8"))
if len(towns) != meta["towns_with_prices"]:
    fail(f"towns.json rows {len(towns)} != meta towns_with_prices {meta['towns_with_prices']}")
quarters = json.loads((data / "quarters.json").read_text(encoding="utf-8"))
if quarters.get("deals_through") != meta["deals_through"]:
    fail(f"quarters deals_through {quarters.get('deals_through')} != meta {meta['deals_through']}")
if meta["archive_retrieved"][:10] < meta["deals_through"]:
    fail("archive_retrieved predates deals_through")
national = json.loads((data / "national.json").read_text(encoding="utf-8"))["series"]
row = next((r for r in national if r["year"] == meta["latest_full_year"]), None)
if not row or row["clean_sales"] < 10000:
    fail(f"latest full year clean_sales collapsed: {row}")
for name in ("meta.json", "towns.json", "national.json", "valuation.json"):
    if not (data / name).is_file() or (data / name).stat().st_size == 0:
        fail(f"staged data/{name} missing/empty")
print(meta["deals_through"])
PY
)" || fail "staged data refused by guards (see above)"
echo "$(stamp) guards ok: deals_through $BEFORE -> $AFTER"

# --- 4. publish + restart + health gate, rollback on failure -------------
PUBLISH="$BASE/publish.$$"
rm -rf "$PUBLISH"; mkdir -p "$PUBLISH"
cp -p "$STAGING/apps/nadlan2/index.html" "$PUBLISH/index.html" || fail "publish copy failed"
cp -a "$STAGING/apps/nadlan2/data" "$PUBLISH/data" || fail "publish copy failed"
rm -rf "$PREVIOUS"; mkdir -p "$PREVIOUS"
[ -f "$OVERLAY/index.html" ] && mv "$OVERLAY/index.html" "$PREVIOUS/index.html"
[ -d "$OVERLAY/data" ] && mv "$OVERLAY/data" "$PREVIOUS/data"
mv "$PUBLISH/index.html" "$OVERLAY/index.html" && mv "$PUBLISH/data" "$OVERLAY/data" \
  || fail "overlay swap failed"
rmdir "$PUBLISH" 2>/dev/null || true
echo "$(stamp) published overlay; restarting $UNIT"

health_gate() {
  local i body
  for i in $(seq 1 12); do
    body="$(curl -s -m 10 "$HEALTH_URL" || true)"
    if echo "$body" | grep -q '"ok": true' \
       && echo "$body" | grep -q "\"deals_through\": \"$AFTER\""; then
      echo "$(stamp) health ok (attempt $i/12): $body"; return 0
    fi
    sleep 5
  done
  echo "$(stamp) health FAILED after 12 attempts: $HEALTH_URL last=$body"; return 1
}

if "$SYSTEMCTL" --user restart "$UNIT" && health_gate; then
  write_status ok 1 "$TOTAL" "$AFTER"
  rm -f "$FAILED_MARKER"
  echo "$(stamp) ok (changed=1) deals_through $BEFORE -> $AFTER"
  exit 0
fi

echo "$(stamp) restart/health FAILED; rolling back to previous overlay"
rm -rf "$OVERLAY/data" "$OVERLAY/index.html"
[ -f "$PREVIOUS/index.html" ] && mv "$PREVIOUS/index.html" "$OVERLAY/index.html"
[ -d "$PREVIOUS/data" ] && mv "$PREVIOUS/data" "$OVERLAY/data"
AFTER="$BEFORE"
"$SYSTEMCTL" --user restart "$UNIT" && health_gate \
  || echo "$(stamp) ROLLBACK ALSO UNHEALTHY — see ops/runbooks/site-down.md"
fail "publish rolled back after restart/health failure"
