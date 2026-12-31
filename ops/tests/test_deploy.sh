#!/usr/bin/env bash
# Shell unit tests for ops/deploy.sh with stubbed git / systemctl / curl.
# Nothing real is touched: HOME, the repo dirs and the state dir are a
# fresh temp tree, and PATH starts with the stub bin. The DEPLOY_*
# overrides used here are refused by deploy.sh unless DEPLOY_TEST_MODE=1.
#
# Run: bash ops/tests/test_deploy.sh   (exit 0 = all passed)

set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEPLOY="$SCRIPT_DIR/../deploy.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

export HOME="$TMP/home"
mkdir -p "$HOME/funwithdata" "$HOME/bus-map-prototype" "$TMP/bin" "$TMP/state"
export DEPLOY_TEST_MODE=1
export DEPLOY_STATE_DIR="$TMP/state"
export DEPLOY_HEALTH_ATTEMPTS=2
export DEPLOY_HEALTH_DELAY=0
export STUB_LOG="$TMP/calls.log"
export STUB_DIR="$TMP"
PATH="$TMP/bin:/usr/bin:/bin"
export PATH

# Shell warm-up stub: logs its args, exits $STUB_WARM_RC (default 0).
cat > "$TMP/bin/warm-stub" <<'STUB'
#!/usr/bin/env bash
echo "warm $*" >> "$STUB_LOG"
exit "${STUB_WARM_RC:-0}"
STUB
chmod +x "$TMP/bin/warm-stub"
export DEPLOY_WARM_CMD="$TMP/bin/warm-stub"

PASS=0; FAIL=0
ok()   { PASS=$((PASS + 1)); echo "ok   $1"; }
bad()  { FAIL=$((FAIL + 1)); echo "FAIL $1"; }
check() { # $1 label, $2 condition already evaluated as exit code
    if [ "$2" -eq 0 ]; then ok "$1"; else bad "$1"; fi
}

# --- stubs ------------------------------------------------------------------
# git stub: HEAD is $STUB_HEAD (default aaaa...), origin/main is
# $STUB_ORIGIN_HEAD (default bbbb...). `merge` moves HEAD to origin/main
# and drops a "deployed" marker the curl stub can key on;
# `reset --hard <sha>` sets HEAD and clears the marker.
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
    rev-parse)
        if [ "${1:-}" = "origin/main" ]; then
            echo "${STUB_ORIGIN_HEAD:-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb}"
        else
            cat "$head_file"
        fi ;;
    status)
        n=0; [ -f "$STUB_DIR/status-count" ] && n="$(cat "$STUB_DIR/status-count")"
        n=$((n + 1)); echo "$n" > "$STUB_DIR/status-count"
        if [ -n "${STUB_DIRTY:-}" ]; then echo " M apps/buses/app.py"; fi
        if [ -n "${STUB_DIRTY_ON_STATUS_N:-}" ] && [ "$n" -ge "$STUB_DIRTY_ON_STATUS_N" ]; then
            echo " M apps/buses/app.py"
        fi
        exit 0 ;;
    ls-files)
        [ -n "${STUB_ASSUME_UNCHANGED:-}" ] && echo "h apps/buses/app.py"
        [ -n "${STUB_SKIP_WORKTREE:-}" ] && echo "S apps/buses/app.py"
        exit 0 ;;
    fetch)     exit "${STUB_FETCH_RC:-0}" ;;
    merge-base) exit "${STUB_ANCESTOR_RC:-0}" ;;
    merge)
        [ -n "${STUB_MERGE_RC:-}" ] && exit "$STUB_MERGE_RC"
        echo "${STUB_ORIGIN_HEAD:-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb}" > "$head_file"
        touch "$STUB_DIR/deployed"; exit 0 ;;
    reset)     # reset --hard <sha>
        [ -n "${STUB_RESET_RC:-}" ] && exit "$STUB_RESET_RC"
        for a in "$@"; do sha="$a"; done
        echo "$sha" > "$head_file"; rm -f "$STUB_DIR/deployed"; exit 0 ;;
    cat-file)  exit 0 ;;
    symbolic-ref) echo "${STUB_BRANCH:-main}"; exit 0 ;;
    *)         exit 0 ;;
esac
STUB

# systemctl stub: `show` reports MainPID/ActiveEnterTimestamp from files;
# `restart` bumps both, unless STUB_PID_UNCHANGED=1 (a restart that did
# not really restart anything).
cat > "$TMP/bin/systemctl" <<'STUB'
#!/usr/bin/env bash
echo "systemctl $*" >> "$STUB_LOG"
pid_file="$STUB_DIR/pid"; enter_file="$STUB_DIR/enter"
[ -f "$pid_file" ] || echo 1000 > "$pid_file"
[ -f "$enter_file" ] || echo "Mon 2026-12-21 10:00:00 IST" > "$enter_file"
case " $* " in
    *" show "*)
        echo "MainPID=$(cat "$pid_file")"
        echo "ActiveEnterTimestamp=$(cat "$enter_file")"
        echo "LoadState=${STUB_LOAD_STATE:-loaded}"
        exit 0 ;;
    *" restart "*)
        [ -n "${STUB_SYSTEMCTL_RC:-}" ] && exit "$STUB_SYSTEMCTL_RC"
        if [ -z "${STUB_PID_UNCHANGED:-}" ]; then
            echo $(( $(cat "$pid_file") + 1 )) > "$pid_file"
            echo "Mon 2026-12-21 10:0$(( $(cat "$pid_file") % 10 )):00 IST" > "$enter_file"
        fi
        exit 0 ;;
    *) exit 0 ;;
esac
STUB

# curl stub: answers like the real sites (exact bodies per URL) and
# appends the HTTP code the way deploy.sh asks for it with -w.
# STUB_HTTP_CODE / STUB_HTTP_CODE_WHEN_DEPLOYED change the code (e.g.
# 302); STUB_BODY_PREFIX_WHEN_DEPLOYED puts junk before the real body
# (anchored-pattern check); STUB_WRONG_MARKER_WHEN_DEPLOYED serves
# another site's page. STUB_CURL_*_FAIL exits 22 (connection failure).
cat > "$TMP/bin/curl" <<'STUB'
#!/usr/bin/env bash
echo "curl $*" >> "$STUB_LOG"
for a in "$@"; do url="$a"; done
[ -n "${STUB_CURL_ALWAYS_FAIL:-}" ] && exit 22
deployed=0; [ -f "$STUB_DIR/deployed" ] && deployed=1
if [ -n "${STUB_CURL_FAIL_WHEN_DEPLOYED:-}" ] && [ "$deployed" -eq 1 ]; then
    exit 22
fi
case "$url" in
    *bus2.ziondata.link*|*127.0.0.1:8795*)
        body="<!doctype html>
<html><head><title>Israel's buses, live · prototype</title></head><body>busmap</body></html>"
        [ "$deployed" -eq 1 ] && [ -n "${STUB_WRONG_MARKER_WHEN_DEPLOYED:-}" ] && \
            body="<!doctype html>
<html><head><title>Some other site</title></head><body>wrong</body></html>" ;;
    *nadlan2.ziondata.link*|*127.0.0.1:8785*)
        body='<!DOCTYPE html>
<html lang="en"><head><title>Nadlan · What homes in Israel sold for</title></head><body>nadlan2</body></html>'
        [ "$deployed" -eq 1 ] && [ -n "${STUB_WRONG_MARKER_WHEN_DEPLOYED:-}" ] && \
            body='<!DOCTYPE html>
<html><head><title>Some other site</title></head><body>wrong</body></html>' ;;
    */api/pipeline) body='{"status": "ok", "total_chains": 3}' ;;
    */api/health)   body='{"ok": true, "status": "ok", "age_s": 42}' ;;  # real hub/planes/flights-api shape; govmap exact body also matches
    */_stcore/health) body='ok' ;;
    *) body='ok' ;;
esac
if [ "$deployed" -eq 1 ] && [ -n "${STUB_BODY_PREFIX_WHEN_DEPLOYED:-}" ]; then
    body="junk $body"
fi
code="${STUB_HTTP_CODE:-200}"
if [ "$deployed" -eq 1 ] && [ -n "${STUB_HTTP_CODE_WHEN_DEPLOYED:-}" ]; then
    code="$STUB_HTTP_CODE_WHEN_DEPLOYED"
fi
printf '%s\n%s' "$body" "$code"
exit 0
STUB
chmod +x "$TMP/bin/git" "$TMP/bin/systemctl" "$TMP/bin/curl"

reset_world() {
    : > "$STUB_LOG"
    rm -f "$TMP/deployed" "$TMP/status-count" "$TMP/state"/*.previous "$TMP/state"/*.pending
    echo "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" > "$TMP/head"
    echo 1000 > "$TMP/pid"
    echo "Mon 2026-12-21 10:00:00 IST" > "$TMP/enter"
    unset STUB_DIRTY STUB_DIRTY_ON_STATUS_N STUB_BRANCH STUB_ANCESTOR_RC \
          STUB_FETCH_RC STUB_MERGE_RC STUB_RESET_RC STUB_SYSTEMCTL_RC \
          STUB_CURL_ALWAYS_FAIL STUB_CURL_FAIL_WHEN_DEPLOYED \
          STUB_HTTP_CODE STUB_HTTP_CODE_WHEN_DEPLOYED \
          STUB_BODY_PREFIX_WHEN_DEPLOYED STUB_WRONG_MARKER_WHEN_DEPLOYED \
          STUB_ASSUME_UNCHANGED STUB_SKIP_WORKTREE STUB_PID_UNCHANGED STUB_LOAD_STATE \
          STUB_ORIGIN_HEAD STUB_WARM_RC
}
run_deploy() { bash "$DEPLOY" "$@" > "$TMP/out" 2>&1; echo $?; }
log_has() { grep -qF "$1" "$STUB_LOG"; }
log_lacks() { ! grep -qF "$1" "$STUB_LOG"; }
state_is() { [ -f "$TMP/state/$1.previous" ] && [ "$(cat "$TMP/state/$1.previous")" = "$2" ]; }
no_pending() { [ ! -e "$TMP/state/$1.pending" ]; }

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
no_pending buses; check "dry-run writes no pending marker" $?

# 3. Dirty tracked tree stops the deploy.
reset_world; export STUB_DIRTY=1
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "dirty tree stops (rc=4)" $?
log_lacks "systemctl"; check "dirty tree: no restart" $?
unset STUB_DIRTY

# 4. Local commits / divergence stop the deploy (after fetch, before merge).
reset_world; export STUB_ANCESTOR_RC=1
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "local commits stop (rc=4)" $?
log_has "fetch"; check "local commits: fetch happened first" $?
log_lacks "merge --ff-only"; check "local commits: no merge" $?
log_lacks "systemctl"; check "local commits: no restart" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "local commits: rollback point not overwritten" $?
unset STUB_ANCESTOR_RC

# 5. Happy deploy: ff-only, only that unit restarted (and verifiably so),
#    previous recorded after the merge, local + public health probed
#    with exact-200/no-redirect curl, pending marker cleared.
reset_world
rc="$(run_deploy buses)"
[ "$rc" -eq 0 ]; check "happy deploy exits 0" $?
log_has "merge --ff-only origin/main"; check "happy deploy fast-forwards only" $?
log_has "systemctl --user restart ziondata-buses.service"; check "happy deploy restarts buses unit" $?
[ "$(grep -c 'systemctl --user restart' "$STUB_LOG")" -eq 1 ]
check "happy deploy restarts exactly one unit" $?
grep -q "restart verified: ziondata-buses.service MainPID 1000 -> 1001" "$TMP/out"
check "happy deploy verifies MainPID changed" $?
state_is buses "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
check "previous HEAD recorded outside repo" $?
no_pending buses; check "happy deploy clears pending marker" $?
log_has "curl -sS --max-time 10 -w"
check "health probe asks curl for the HTTP code" $?
log_has "http://127.0.0.1:8720/_stcore/health"; check "local health probed" $?
log_has "https://bus.ziondata.link/_stcore/health"; check "public health probed" $?
log_lacks "curl -L"; check "health probe never follows redirects" $?
log_lacks "curl -fsS"; check "health probe does not rely on curl -f" $?
log_has "warm --port 8720 --marker ziondata link preview --public-url https://bus.ziondata.link/ --deadline 210"
check "happy deploy warms the shell and verifies its marker" $?

# 6. Unhealthy new code: auto-rollback to previous, restart again, rc=1.
#    State after the rollback reset records the new commit, so a manual
#    --rollback would toggle forward to it.
reset_world; export STUB_CURL_FAIL_WHEN_DEPLOYED=1
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "unhealthy deploy exits 1" $?
log_has "reset --hard aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
check "auto-rollback resets to previous" $?
[ "$(grep -c 'systemctl --user restart ziondata-buses.service' "$STUB_LOG")" -eq 2 ]
check "auto-rollback restarts the same unit again" $?
grep -q "auto-rollback ok" "$TMP/out"; check "auto-rollback reported" $?
state_is buses "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
check "auto-rollback records new commit as toggle target" $?
no_pending buses; check "auto-rollback clears pending marker" $?
unset STUB_CURL_FAIL_WHEN_DEPLOYED

# 7. Rollback also unhealthy: still rc=1, loud message, runbook pointer,
#    pending marker left so the next run refuses.
reset_world; export STUB_CURL_ALWAYS_FAIL=1
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "double failure exits 1" $?
grep -q "AUTO-ROLLBACK ALSO UNHEALTHY" "$TMP/out"; check "double failure is loud" $?
grep -q "site-down.md" "$TMP/out"; check "double failure points at runbook" $?
[ -e "$TMP/state/buses.pending" ]; check "double failure leaves pending marker" $?
unset STUB_CURL_ALWAYS_FAIL

# 8. Manual rollback uses the recorded commit and toggles.
reset_world
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 0 ]; check "manual rollback exits 0" $?
log_has "reset --hard cccccccccccccccccccccccccccccccccccccccc"
check "manual rollback resets to recorded commit" $?
state_is buses "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
check "manual rollback records where it came from (toggle)" $?
no_pending buses; check "manual rollback clears pending marker" $?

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

# 11. busmap deploys its own checkout, restarts only its unit, probes /
#     and requires its own title marker.
reset_world
rc="$(run_deploy busmap)"
[ "$rc" -eq 0 ]; check "busmap deploy exits 0" $?
log_has "git -C $HOME/bus-map-prototype"; check "busmap uses bus-map-prototype checkout" $?
log_has "systemctl --user restart ziondata-busmap.service"; check "busmap restarts its unit" $?
log_has "http://127.0.0.1:8795/"; check "busmap local health is / on 8795" $?

# 12. supermarket2 gates on /api/pipeline status; flights-api on
#     /api/health; nadlan2 on its own title marker.
reset_world
rc="$(run_deploy supermarket2)"
[ "$rc" -eq 0 ]; check "supermarket2 deploy exits 0" $?
log_has "http://127.0.0.1:8800/api/pipeline"; check "supermarket2 health path" $?
log_has "https://supermarket2.ziondata.link/api/pipeline"; check "supermarket2 public health" $?
reset_world
rc="$(run_deploy flights-api)"
[ "$rc" -eq 0 ]; check "flights-api deploy exits 0" $?
log_has "http://127.0.0.1:8765/api/health"; check "flights-api health path" $?
reset_world
rc="$(run_deploy nadlan2)"
[ "$rc" -eq 0 ]; check "nadlan2 deploy exits 0" $?
log_has "http://127.0.0.1:8785/"; check "nadlan2 local health is / on 8785" $?
log_has "https://nadlan2.ziondata.link/"; check "nadlan2 public health" $?

# 12b. other gates on Streamlit /_stcore/health, restarts only its unit.
reset_world
rc="$(run_deploy other)"
[ "$rc" -eq 0 ]; check "other deploy exits 0" $?
log_has "systemctl --user restart ziondata-other.service"; check "other restarts its unit" $?
log_has "http://127.0.0.1:8810/_stcore/health"; check "other local health path" $?
log_has "https://other.ziondata.link/_stcore/health"; check "other public health" $?

# 13. Fetch failure: nothing merged or restarted, rollback point kept.
reset_world; export STUB_FETCH_RC=1
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/hub.previous"
rc="$(run_deploy hub)"
[ "$rc" -eq 1 ]; check "fetch failure exits 1" $?
log_lacks "merge"; check "fetch failure: no merge" $?
log_lacks "systemctl"; check "fetch failure: no restart" $?
state_is hub "cccccccccccccccccccccccccccccccccccccccc"
check "fetch failure: rollback point preserved" $?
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

# 16. A 302 from the new code is a health failure, not a pass: exact
#     200 required, redirects not followed. Auto-rollback then succeeds.
reset_world; export STUB_HTTP_CODE_WHEN_DEPLOYED=302
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "302 deploy exits 1" $?
grep -q "auto-rollback ok" "$TMP/out"; check "302 triggers auto-rollback" $?
log_has "reset --hard aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
check "302 auto-rollback resets to previous" $?
unset STUB_HTTP_CODE_WHEN_DEPLOYED

# 17. Anchored body: junk before the real body fails, even though the
#     expected substring is present.
reset_world; export STUB_BODY_PREFIX_WHEN_DEPLOYED=1
rc="$(run_deploy hub)"
[ "$rc" -eq 1 ]; check "unanchored body deploy exits 1" $?
grep -q "auto-rollback ok" "$TMP/out"; check "unanchored body triggers auto-rollback" $?
unset STUB_BODY_PREFIX_WHEN_DEPLOYED

# 18. Wrong site's page (marker mismatch) fails for busmap and nadlan2.
for site in busmap nadlan2; do
    reset_world; export STUB_WRONG_MARKER_WHEN_DEPLOYED=1
    rc="$(run_deploy "$site")"
    [ "$rc" -eq 1 ]; check "wrong marker fails $site deploy (rc=1)" $?
    grep -q "auto-rollback ok" "$TMP/out"; check "wrong marker auto-rolls back $site" $?
    unset STUB_WRONG_MARKER_WHEN_DEPLOYED
done

# 19. No-op deploy (already at origin/main): restart + health, but no
#     merge, no pending marker, recorded rollback point preserved.
reset_world; export STUB_ORIGIN_HEAD="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses)"
[ "$rc" -eq 0 ]; check "no-op deploy exits 0" $?
grep -q "no-op" "$TMP/out"; check "no-op deploy says so" $?
log_lacks "merge --ff-only"; check "no-op deploy merges nothing" $?
[ "$(grep -c 'systemctl --user restart' "$STUB_LOG")" -eq 1 ]
check "no-op deploy still restarts the unit" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "no-op deploy preserves recorded rollback point" $?
no_pending buses; check "no-op deploy writes no pending marker" $?
unset STUB_ORIGIN_HEAD

# 20. Merge failure: rollback point preserved, nothing restarted,
#     pending marker cleared (HEAD verified unchanged).
reset_world; export STUB_MERGE_RC=1
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "merge failure exits 1" $?
log_lacks "systemctl"; check "merge failure: no restart" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "merge failure preserves recorded rollback point" $?
no_pending buses; check "merge failure clears pending marker" $?
unset STUB_MERGE_RC

# 21. Overrides without DEPLOY_TEST_MODE=1 are refused, before anything
#     runs; with DEPLOY_TEST_MODE=1 the same override is accepted
#     (every other test here runs that way).
reset_world
env -u DEPLOY_TEST_MODE bash "$DEPLOY" buses > "$TMP/out" 2>&1; rc=$?
[ "$rc" -eq 2 ]; check "override without test mode refused (rc=2)" $?
grep -q "DEPLOY_TEST_MODE" "$TMP/out"; check "override refusal names the gate" $?
log_lacks "systemctl"; check "override refusal: no systemctl call" $?
reset_world
env -u DEPLOY_TEST_MODE -u DEPLOY_STATE_DIR -u DEPLOY_HEALTH_ATTEMPTS \
    -u DEPLOY_HEALTH_DELAY DEPLOY_REPO_DIR=/tmp/evil \
    bash "$DEPLOY" buses > "$TMP/out" 2>&1; rc=$?
[ "$rc" -eq 2 ]; check "repo override without test mode refused (rc=2)" $?
grep -q "DEPLOY_REPO_DIR" "$TMP/out"; check "repo override refusal names the variable" $?
reset_world
rc="$(run_deploy buses --dry-run)"
[ "$rc" -eq 0 ]; check "overrides accepted with DEPLOY_TEST_MODE=1" $?

# 22. assume-unchanged / skip-worktree files stop the deploy: they hide
#     changes from git status, so a merge could clobber them.
reset_world; export STUB_ASSUME_UNCHANGED=1
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "assume-unchanged stops deploy (rc=4)" $?
grep -q "assume-unchanged" "$TMP/out"; check "assume-unchanged is named" $?
log_lacks "merge --ff-only"; check "assume-unchanged: no merge" $?
log_lacks "systemctl"; check "assume-unchanged: no restart" $?
unset STUB_ASSUME_UNCHANGED
reset_world; export STUB_SKIP_WORKTREE=1
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "skip-worktree stops deploy (rc=4)" $?
unset STUB_SKIP_WORKTREE

# 23. Tree goes dirty after the initial check: re-checked before merge.
reset_world; export STUB_DIRTY_ON_STATUS_N=2
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "dirty before merge stops deploy (rc=4)" $?
log_lacks "merge --ff-only"; check "dirty before merge: no merge" $?
log_lacks "systemctl"; check "dirty before merge: no restart" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "dirty before merge: rollback point preserved" $?
no_pending buses; check "dirty before merge: no pending marker" $?
unset STUB_DIRTY_ON_STATUS_N

# 24. Tree goes dirty before a rollback reset: re-checked, no reset,
#     rollback point not toggled.
reset_world; export STUB_DIRTY_ON_STATUS_N=2
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 4 ]; check "dirty before reset stops rollback (rc=4)" $?
log_lacks "reset --hard"; check "dirty before reset: no reset" $?
log_lacks "systemctl"; check "dirty before reset: no restart" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "dirty before reset: rollback point preserved" $?
unset STUB_DIRTY_ON_STATUS_N

# 25. A leftover pending marker refuses deploy, rollback and dry-run.
reset_world
printf 'site=buses\nlabel=deploy buses\nfrom=aaaa\nto=bbbb\n' > "$TMP/state/buses.pending"
rc="$(run_deploy buses)"
[ "$rc" -eq 4 ]; check "pending marker stops deploy (rc=4)" $?
grep -q "pending" "$TMP/out"; check "pending marker is named" $?
log_lacks "systemctl"; check "pending marker: no restart" $?
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 4 ]; check "pending marker stops rollback (rc=4)" $?
rc="$(run_deploy buses --dry-run)"
[ "$rc" -eq 4 ]; check "pending marker stops dry-run (rc=4)" $?

# 26. A restart that changes neither MainPID nor ActiveEnterTimestamp
#     is not trusted: deploy fails, auto-rollback is attempted, and
#     the pending marker is left.
reset_world; export STUB_PID_UNCHANGED=1
rc="$(run_deploy buses)"
[ "$rc" -eq 1 ]; check "unchanged MainPID deploy exits 1" $?
grep -q "did not change MainPID" "$TMP/out"; check "unchanged MainPID is named" $?
grep -q "AUTO-ROLLBACK ALSO UNHEALTHY" "$TMP/out"
check "unchanged MainPID auto-rollback also unverified" $?
[ -e "$TMP/state/buses.pending" ]; check "unchanged MainPID leaves pending marker" $?
unset STUB_PID_UNCHANGED

# 27. Manual rollback reset failure: state is written only after a
#     successful reset, so the recorded point survives; pending left.
reset_world; export STUB_RESET_RC=1
echo "cccccccccccccccccccccccccccccccccccccccc" > "$TMP/state/buses.previous"
rc="$(run_deploy buses --rollback)"
[ "$rc" -eq 1 ]; check "reset failure rollback exits 1" $?
state_is buses "cccccccccccccccccccccccccccccccccccccccc"
check "reset failure preserves recorded rollback point" $?
[ -e "$TMP/state/buses.pending" ]; check "reset failure leaves pending marker" $?
log_lacks "systemctl --user restart"; check "reset failure: no restart" $?
unset STUB_RESET_RC

# 28. Supermarkets deploy also restarts its background-jobs companion
#     unit (same checkout), verified like the site unit; other sites
#     restart exactly one unit (covered by test 5).
reset_world
rc="$(run_deploy supermarkets)"
[ "$rc" -eq 0 ]; check "supermarkets deploy exits 0" $?
log_has "systemctl --user restart ziondata-supermarkets.service"
check "supermarkets deploy restarts the site unit" $?
log_has "systemctl --user restart ziondata-supermarkets-jobs.service"
check "supermarkets deploy restarts the jobs companion unit" $?
[ "$(grep -c 'systemctl --user restart' "$STUB_LOG")" -eq 2 ]
check "supermarkets deploy restarts exactly two units" $?

# 29. Shell warm failure fails the deploy gate: health ok but the served
#     page never carries the marker, so the deploy auto-rolls-back (rc=1)
#     instead of leaving first visitors a blank page.
reset_world; export STUB_WARM_RC=1
rc="$(run_deploy flights)"
[ "$rc" -eq 1 ]; check "warm failure fails deploy (rc=1)" $?
log_has "warm --port 8770 --marker ziondata-shell --public-url https://flights.ziondata.link/ --deadline 210"
check "warm failure: flights shell warm attempted" $?
grep -q "shell FAILED" "$TMP/out"; check "warm failure is named in output" $?
unset STUB_WARM_RC

# 30. Non-Streamlit sites have no shell marker and never warm.
reset_world
rc="$(run_deploy hub)"
[ "$rc" -eq 0 ]; check "hub deploy exits 0" $?
log_lacks "warm --port"; check "hub deploy does not warm (no Streamlit shell)" $?

echo
echo "passed $PASS, failed $FAIL"
[ "$FAIL" -eq 0 ]
