#!/usr/bin/env bash
# Shell unit tests for ops/deploy.sh with stubbed git / systemctl / curl.
# Nothing real is touched: HOME, the repo dirs and the state dir are a
# fresh temp tree, and PATH starts with the stub bin.
#
# Run: bash ops/tests/test_deploy.sh   (exit 0 = all passed)

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEPLOY="$SCRIPT_DIR/../deploy.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

export HOME="$TMP/home"
mkdir -p "$HOME/funwithdata" "$HOME/bus-map-prototype" "$TMP/bin" "$TMP/state"
export DEPLOY_STATE_DIR="$TMP/state"
export DEPLOY_HEALTH_ATTEMPTS=2
export DEPLOY_HEALTH_DELAY=0
export STUB_LOG="$TMP/calls.log"
export STUB_DIR="$TMP"
PATH="$TMP/bin:/usr/bin:/bin"
export PATH

PASS=0; FAIL=0
ok()   { PASS=$((PASS + 1)); echo "ok   $1"; }
bad()  { FAIL=$((FAIL + 1)); echo "FAIL $1"; }
check() { # $1 label, $2 condition already evaluated as exit code
    if [ "$2" -eq 0 ]; then ok "$1"; else bad "$1"; fi
}

# --- stubs ------------------------------------------------------------------
# git stub: HEAD is $STUB_HEAD (default aaaa...), origin/main is bbbb....
# `merge` moves HEAD to origin/main and drops a "deployed" marker the curl
# stub can key on; `reset --hard <sha>` sets HEAD and clears the marker.
cat > "$TMP/bin/git" <<'STUB'
#!/usr/bin/env bash
echo "git $*" >> "$STUB_LOG"
# strip -C <dir> and -c <kv>
while [ $# -gt 0 ]; do
    case "$1" in
        -C|-c) shift 2 ;;
        *) break ;;
    esac
done
cmd="${1:-}"; shift || true
head_file="$STUB_DIR/head"
[ -f "$head_file" ] || echo "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" > "$head_file"
case "$cmd" in
    rev-parse) cat "$head_file" ;;
    status)    [ -n "${STUB_DIRTY:-}" ] && echo " M apps/buses/app.py"; exit 0 ;;
    fetch)     exit "${STUB_FETCH_RC:-0}" ;;
    merge-base) exit "${STUB_ANCESTOR_RC:-0}" ;;
    merge)     echo "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" > "$head_file"
               touch "$STUB_DIR/deployed"; exit 0 ;;
    reset)     # reset --hard <sha>
               for a in "$@"; do sha="$a"; done
               echo "$sha" > "$head_file"; rm -f "$STUB_DIR/deployed"; exit 0 ;;
    cat-file)  exit 0 ;;
    symbolic-ref) echo "${STUB_BRANCH:-main}"; exit 0 ;;
    *)         exit 0 ;;
esac
STUB

cat > "$TMP/bin/systemctl" <<'STUB'
#!/usr/bin/env bash
echo "systemctl $*" >> "$STUB_LOG"
exit "${STUB_SYSTEMCTL_RC:-0}"
STUB

# curl stub: fails when STUB_CURL_ALWAYS_FAIL=1, or when the "deployed"
# marker exists and STUB_CURL_FAIL_WHEN_DEPLOYED=1 (new code unhealthy,
# rolled-back code healthy).
cat > "$TMP/bin/curl" <<'STUB'
#!/usr/bin/env bash
echo "curl $*" >> "$STUB_LOG"
[ -n "${STUB_CURL_ALWAYS_FAIL:-}" ] && exit 22
if [ -n "${STUB_CURL_FAIL_WHEN_DEPLOYED:-}" ] && [ -f "$STUB_DIR/deployed" ]; then
    exit 22
fi
echo '{"ok": true} ok'
exit 0
STUB
chmod +x "$TMP/bin/git" "$TMP/bin/systemctl" "$TMP/bin/curl"

reset_world() {
    : > "$STUB_LOG"
    rm -f "$TMP/deployed" "$TMP/state"/*.previous
    echo "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" > "$TMP/head"
    unset STUB_DIRTY STUB_BRANCH STUB_ANCESTOR_RC STUB_FETCH_RC STUB_SYSTEMCTL_RC \
          STUB_CURL_ALWAYS_FAIL STUB_CURL_FAIL_WHEN_DEPLOYED
}
run_deploy() { bash "$DEPLOY" "$@" > "$TMP/out" 2>&1; echo $?; }
log_has() { grep -qF "$1" "$STUB_LOG"; }
log_lacks() { ! grep -qF "$1" "$STUB_LOG"; }

# 1. Unknown / forbidden sites are refused before anything runs.
for site in clinic leahmass tunnel ziondata-tunnel osrm health backup ""; do
    reset_world
    rc="$(run_deploy "$site")"
    [ "$rc" -eq 2 ]; check "refuses site '$site' (rc=2)" $?
    log_lacks "systemctl"; check "  no systemctl call for '$site'" $?
done

# 2. Dry run: plan printed, nothing mutated, no restart, no state file.
reset_world
rc="$(run_deploy buses --dry-run)"
[ "$rc" -eq 0 ]; check "dry-run exits 0" $?
grep -q "dry run" "$TMP/out"; check "dry-run says so" $?
log_lacks "systemctl"; check "dry-run restarts nothing" $?
log_lacks "merge"; check "dry-run merges nothing" $?
[ ! -e "$TMP/state/buses.previous" ]; check "dry-run writes no state" $?

# 3. Dirty tracked tree stops the deploy.
reset_world; export STUB_DIRTY=1
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "dirty tree stops (rc=4)" $?
log_lacks "systemctl"; check "dirty tree: no restart" $?
unset STUB_DIRTY

# 4. Local commits / divergence stop the deploy (after fetch, before merge).
reset_world; export STUB_ANCESTOR_RC=1
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "local commits stop (rc=4)" $?
log_has "fetch"; check "local commits: fetch happened first" $?
log_lacks "merge --ff-only"; check "local commits: no merge" $?
log_lacks "systemctl"; check "local commits: no restart" $?
[ ! -e "$TMP/state/buses.previous" ]; check "local commits: rollback point not overwritten" $?
unset STUB_ANCESTOR_RC

# 5. Happy deploy: ff-only, only that unit restarted, previous recorded,
#    local + public health probed.
reset_world
rc="$(run_deploy buses)"
[ "$rc" -eq 0 ]; check "happy deploy exits 0" $?
log_has "merge --ff-only origin/main"; check "happy deploy fast-forwards only" $?
log_has "systemctl --user restart ziondata-buses.service"; check "happy deploy restarts buses unit" $?
[ "$(grep -c 'systemctl' "$STUB_LOG")" -eq 1 ]; check "happy deploy restarts exactly one unit" $?
[ "$(cat "$TMP/state/buses.previous")" = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" ]
check "previous HEAD recorded outside repo" $?
log_has "curl -fsS --max-time 10 http://127.0.0.1:8720/_stcore/health"
check "local health probed" $?
log_has "https://bus.ziondata.link/_stcore/health"; check "public health probed" $?

# 6. Unhealthy new code: auto-rollback to previous, restart again, rc=1.
reset_world; export STUB_CURL_FAIL_WHEN_DEPLOYED=1
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "unhealthy deploy exits 1" $?
log_has "reset --hard aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
check "auto-rollback resets to previous" $?
[ "$(grep -c 'systemctl --user restart ziondata-buses.service' "$STUB_LOG")" -eq 2 ]
check "auto-rollback restarts the same unit again" $?
grep -q "auto-rollback ok" "$TMP/out"; check "auto-rollback reported" $?
unset STUB_CURL_FAIL_WHEN_DEPLOYED

# 7. Rollback also unhealthy: still rc=1, loud message, runbook pointer.
reset_world; export STUB_CURL_ALWAYS_FAIL=1
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "double failure exits 1" $?
grep -q "AUTO-ROLLBACK ALSO UNHEALTHY" "$TMP/out"; check "double failure is loud" $?
grep -q "site-down.md" "$TMP/out"; check "double failure points at runbook" $?
unset STUB_CURL_ALWAYS_FAIL

# 8. Manual rollback uses the recorded commit and toggles.
reset_world
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 0 ]; check "manual rollback exits 0" $?
log_has "reset --hard cccccccccccccccccccccccccccccccccccccccc"
check "manual rollback resets to recorded commit" $?
[ "$(cat "$TMP/state/buses.previous")" = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" ]
check "manual rollback records where it came from (toggle)" $?

# 9. Manual rollback with no recorded commit stops cleanly.
reset_world
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 4 ]; check "rollback without state stops (rc=4)" $?
log_lacks "systemctl"; check "rollback without state: no restart" $?

# 10. Lock held by someone else: rc=3, nothing runs.
reset_world
( flock -x "$TMP/state/deploy.lock" sleep 3 ) &
sleep 0.5
rc="$(run_deploy buses)"
[ "$rc" -eq 3 ]; check "held lock stops (rc=3)" $?
log_lacks "systemctl"; check "held lock: no restart" $?
wait

# 11. busmap deploys its own checkout, restarts only its unit, probes /.
reset_world
rc="$(run_deploy busmap)"
[ "$rc" -eq 0 ]; check "busmap deploy exits 0" $?
log_has "git -C $HOME/bus-map-prototype"; check "busmap uses bus-map-prototype checkout" $?
log_has "systemctl --user restart ziondata-busmap.service"; check "busmap restarts its unit" $?
log_has "http://127.0.0.1:8795/"; check "busmap local health is / on 8795" $?

# 12. supermarket2 gates on /api/pipeline; flights-api on /api/health.
reset_world
rc="$(run_deploy supermarket2)"
[ "$rc" -eq 0 ]; check "supermarket2 deploy exits 0" $?
log_has "http://127.0.0.1:8800/api/pipeline"; check "supermarket2 health path" $?
log_has "https://supermarket2.ziondata.link/api/pipeline"; check "supermarket2 public health" $?
reset_world
rc="$(run_deploy flights-api)"
[ "$rc" -eq 0 ]; check "flights-api deploy exits 0" $?
log_has "http://127.0.0.1:8765/api/health"; check "flights-api health path" $?

# 13. Fetch failure: nothing merged or restarted.
reset_world; export STUB_FETCH_RC=1
rc="$(run_deploy hub)"
[ "$rc" -eq 1 ]; check "fetch failure exits 1" $?
log_lacks "merge"; check "fetch failure: no merge" $?
log_lacks "systemctl"; check "fetch failure: no restart" $?
unset STUB_FETCH_RC

# 14. A work branch in the live checkout stops deploy and rollback.
reset_world; export STUB_BRANCH=feat/something
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "work branch stops deploy (rc=4)" $?
log_lacks "systemctl"; check "work branch: no restart" $?
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 4 ]; check "work branch stops rollback (rc=4)" $?
unset STUB_BRANCH

# 15. No arguments at all is a usage error, not a crash.
reset_world
rc="$(run_deploy)"
[ "$rc" -eq 2 ]; check "no args is usage (rc=2)" $?

echo
echo "passed $PASS, failed $FAIL"
[ "$FAIL" -eq 0 ]
