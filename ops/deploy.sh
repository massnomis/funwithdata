#!/usr/bin/env bash
# deploy.sh — one-command deploy / rollback for one ziondata site on the PC
# (WSL Ubuntu, systemd user units). See ops/runbooks/ for the human version.
#
# Usage:
#   ops/deploy.sh <site>              fetch, fast-forward to origin/main,
#                                     restart only that site's unit, then
#                                     health-check it locally and publicly.
#                                     On any failure after the update, roll
#                                     back to the previous commit, restart,
#                                     and health-check again.
#   ops/deploy.sh <site> --rollback   go back to the commit recorded before
#                                     the last deploy of that site (running
#                                     it again toggles forward).
#   ops/deploy.sh <site> --dry-run    print the plan and run the read-only
#                                     checks; change nothing.
#
# Sites (allowlist — anything else is refused, including clinic/leahmass
# units and the tunnel, which this script must never restart):
#   hub buses busmap supermarkets supermarket2 mapping nadlan nadlan2
#   flights flights-api planes govmap other weather weather-streamlit nachalot
#
# Safety properties:
#   - Refuses to run with uncommitted changes to tracked files, with
#     assume-unchanged / skip-worktree files (which hide changes from
#     `git status`), or when the checkout has local commits / has
#     diverged from origin/main. Cleanliness is re-checked immediately
#     before the merge and before every reset, not just at the start.
#   - Updates are fast-forward only (git merge --ff-only origin/main).
#   - The rollback point (<state>/<site>.previous) is written only after
#     HEAD actually changes: after a successful merge on deploy, and
#     after a successful reset on rollback. A failed merge, a failed
#     reset, and a no-op deploy (already at origin/main) all leave the
#     previously recorded rollback point untouched.
#   - Before HEAD moves, a pending marker (<state>/<site>.pending) is
#     written naming the from/to commits. It is cleared only once the
#     unit is restarted and healthy (or safely back where it started).
#     If the script is interrupted or the site is left unhealthy, the
#     marker stays and the next run for that site refuses until a human
#     has checked the checkout and unit and removed the marker.
#   - Health gate: exactly HTTP 200 (redirects are not followed, so a
#     302 fails), with the body matched against an anchored pattern for
#     that site — a page that merely contains "ok" somewhere, or some
#     other site's page, does not pass.
#   - A restart must be real: MainPID / ActiveEnterTimestamp are read
#     before and after `systemctl restart`, and the gate fails if
#     neither changed (health of the old process proves nothing).
#   - Only the one named unit is restarted, plus — for supermarkets —
#     its background-jobs companion (ziondata-supermarkets-jobs.service)
#     when that unit is installed, so the collection loop loads the same
#     code as the site instead of running the previous commit until its
#     next restart. A lock file stops two deploys
#     (of any site, since most share one checkout) running at once.
#   - busmap runs from its own checkout (~/bus-map-prototype); every other
#     site deploys the shared ~/funwithdata checkout but restarts only its
#     own unit. Deploying (or rolling back) therefore also changes the
#     code the other units will load at their next restart — including a
#     restart by ziondata-health.timer, which checks every 3 minutes and
#     restarts a site after repeated failed checks, and including
#     Restart=always after a crash. The deploy lock does not stop the
#     health timer. For a change you want to watch closely, stop the
#     timer first (`systemctl --user stop ziondata-health.timer`),
#     deploy, verify, then start it again — and do not leave it stopped.
#
# Overrides (DEPLOY_REPO_DIR, DEPLOY_BUSMAP_REPO_DIR, DEPLOY_STATE_DIR,
# DEPLOY_LOCK_FILE, DEPLOY_HEALTH_ATTEMPTS, DEPLOY_HEALTH_DELAY,
# DEPLOY_CURL_TIMEOUT, DEPLOY_WARM_CMD) exist for the stub tests and are refused unless
# DEPLOY_TEST_MODE=1, so a stray environment variable can never silently
# redirect a real deploy at another checkout, state dir or lock.
#
# Exit codes: 0 ok · 1 deploy/rollback failed (auto-rollback attempted
# where applicable) · 2 usage / refused site / refused override ·
# 3 another deploy holds the lock · 4 preflight stop (dirty or hidden
# changes, local commits, bad or pending state).

set -uo pipefail
export GIT_TERMINAL_PROMPT=0

# --- environment overrides are test-only ------------------------------------
if [ -n "${DEPLOY_TEST_MODE:-}" ] && [ "$DEPLOY_TEST_MODE" != "1" ] && [ "$DEPLOY_TEST_MODE" != "0" ]; then
    echo "refusing: DEPLOY_TEST_MODE must be 1 (tests) or unset, not '$DEPLOY_TEST_MODE'" >&2
    exit 2
fi
if [ "${DEPLOY_TEST_MODE:-}" != "1" ]; then
    for var in DEPLOY_REPO_DIR DEPLOY_BUSMAP_REPO_DIR DEPLOY_STATE_DIR \
               DEPLOY_LOCK_FILE DEPLOY_HEALTH_ATTEMPTS DEPLOY_HEALTH_DELAY \
               DEPLOY_CURL_TIMEOUT DEPLOY_WARM_CMD; do
        if [ -n "${!var+x}" ]; then
            echo "refusing: $var is set but DEPLOY_TEST_MODE is not 1." >&2
            echo "overrides are for the stub tests only; unset $var for a real deploy." >&2
            exit 2
        fi
    done
fi

REPO_DIR="${DEPLOY_REPO_DIR:-$HOME/funwithdata}"
BUSMAP_REPO_DIR="${DEPLOY_BUSMAP_REPO_DIR:-$HOME/bus-map-prototype}"
STATE_DIR="${DEPLOY_STATE_DIR:-$HOME/.local/state/funwithdata-deploy}"
LOCK_FILE="${DEPLOY_LOCK_FILE:-$STATE_DIR/deploy.lock}"
HEALTH_ATTEMPTS="${DEPLOY_HEALTH_ATTEMPTS:-12}"
HEALTH_DELAY="${DEPLOY_HEALTH_DELAY:-5}"
CURL_TIMEOUT="${DEPLOY_CURL_TIMEOUT:-10}"
# Shell warm-up command (see warm_gate). Test-only override, like the rest.
WARM_CMD="${DEPLOY_WARM_CMD:-$REPO_DIR/.venv/bin/python $REPO_DIR/ops/warm_shell.py}"

case "$HEALTH_ATTEMPTS" in
    ''|*[!0-9]*|0) echo "refusing: DEPLOY_HEALTH_ATTEMPTS must be a positive integer" >&2; exit 2 ;;
esac
for var in HEALTH_DELAY CURL_TIMEOUT; do
    case "${!var}" in
        ''|*[!0-9.]*|.*|*.*.*) echo "refusing: $var must be a number of seconds" >&2; exit 2 ;;
    esac
done

SITES="hub buses busmap supermarkets supermarket2 mapping nadlan nadlan2 flights flights-api planes govmap other weather weather-streamlit nachalot"

usage() {
    echo "usage: $0 <site> [--rollback] [--dry-run]" >&2
    echo "sites: $SITES" >&2
}

site="${1:-}"
mode="deploy"
dry_run=0
shift || true
for arg in "$@"; do
    case "$arg" in
        --rollback) mode="rollback" ;;
        --dry-run) dry_run=1 ;;
        *) echo "unknown argument: $arg" >&2; usage; exit 2 ;;
    esac
done
[ -n "$site" ] || { usage; exit 2; }

# site -> unit, port, health path, public host, anchored body pattern.
# Health paths follow ops/health_check.py and ops/systemd/ziondata-health.service:
# Streamlit answers /_stcore/health with exactly "ok"; hub/planes/flights-api
# answer /api/health with exactly {"ok": true}; busmap and nadlan2 are gated
# on their own page <title> at the start of the document; supermarket2 is
# gated on /api/pipeline answering with its status object (liveness only —
# a stale pipeline is a data problem, not a deploy failure, and
# ops/data_freshness.py already alerts on it).
unit=""; port=""; health_path=""; host=""; expect=""; repo="$REPO_DIR"; warm_marker=""
case "$site" in
    hub)          unit="ziondata-hub.service";          port=8790; health_path="/api/health";    host="ziondata.link";            expect='^\{"ok":[[:space:]]*true[,}]' ;;
    buses)        unit="ziondata-buses.service";        port=8720; health_path="/_stcore/health"; host="bus.ziondata.link";        expect='^ok[[:space:]]*$'; warm_marker="ziondata link preview" ;;
    busmap)       unit="ziondata-busmap.service";       port=8795; health_path="/";              host="bus2.ziondata.link";       repo="$BUSMAP_REPO_DIR"; expect="^<![Dd][Oo][Cc][Tt][Yy][Pp][Ee] html>.*<title>Israel's buses, live" ;;
    supermarkets) unit="ziondata-supermarkets.service"; port=8730; health_path="/_stcore/health"; host="supermarkets.ziondata.link"; expect='^ok[[:space:]]*$'; warm_marker="ziondata-shell" ;;
    supermarket2) unit="ziondata-supermarket2.service"; port=8800; health_path="/api/pipeline";  host="supermarket2.ziondata.link"; expect='^\{"status":[[:space:]]*"' ;;
    mapping)      unit="ziondata-mapping-aliyah.service"; port=8740; health_path="/_stcore/health"; host="mappingaliya.ziondata.link"; expect='^ok[[:space:]]*$'; warm_marker="ziondata-shell" ;;
    nadlan)       unit="nadlan.service";                port=8760; health_path="/_stcore/health"; host="nadlan.ziondata.link";     expect='^ok[[:space:]]*$'; warm_marker="ziondata-shell" ;;
    nadlan2)      unit="ziondata-nadlan2.service";      port=8785; health_path="/";              host="nadlan2.ziondata.link";    expect='^<![Dd][Oo][Cc][Tt][Yy][Pp][Ee] html>.*<title>Nadlan · What homes in Israel sold for</title>' ;;
    flights)      unit="ziondata-flights.service";      port=8770; health_path="/_stcore/health"; host="flights.ziondata.link";    expect='^ok[[:space:]]*$'; warm_marker="ziondata-shell" ;;
    flights-api)  unit="ziondata-flights-api.service";  port=8765; health_path="/api/health";    host="flights.ziondata.link";    expect='^\{"ok":[[:space:]]*true[,}]' ;;
    planes)       unit="ziondata-planes.service";       port=8750; health_path="/api/health";    host="planes.ziondata.link";     expect='^\{"ok":[[:space:]]*true[,}]' ;;
    other)        unit="ziondata-other.service";        port=8810; health_path="/_stcore/health"; host="other.ziondata.link";        expect='^ok[[:space:]]*$' ;;
    govmap)       unit="ziondata-govmap.service";       port=8820; health_path="/api/health";    host="govmap.ziondata.link";     expect='^\{"ok":[[:space:]]*true\}[[:space:]]*$' ;;
    weather)      unit="ziondata-weather.service";      port=8832; health_path="/api/health";    host="weather.ziondata.link";    expect='^\{"ok":[[:space:]]*true\}[[:space:]]*$' ;;
    nachalot)     unit="ziondata-nachalot.service";     port=8840; health_path="/api/health";    host="nachalot.ziondata.link";   expect='^\{"ok":[[:space:]]*true\}[[:space:]]*$' ;;
    weather-streamlit) unit="ziondata-weather-streamlit.service"; port=8831; health_path="/_stcore/health"; host="weather-app.ziondata.link"; expect='^ok[[:space:]]*$'; warm_marker="ziondata link preview" ;;
    *)
        echo "refusing unknown site: $site" >&2
        echo "allowed sites: $SITES" >&2
        echo "(clinic/leahmass units and the tunnel are never deployed by this script)" >&2
        exit 2
        ;;
esac

# Defence in depth: the allowlist above is the only source of unit names,
# but never restart anything that even looks like clinic/tunnel plumbing.
case "$unit" in
    *leahmass*|*clinic*|*tunnel*|*dash*|*website*)
        echo "refusing to touch unit: $unit" >&2; exit 2 ;;
esac

local_url="http://127.0.0.1:${port}${health_path}"
public_url="https://${host}${health_path}"
state_file="$STATE_DIR/$site.previous"
pending_file="$STATE_DIR/$site.pending"
pending_active=0

log() { printf '%s\n' "$*"; }
err() { printf '%s\n' "$*" >&2; }

# Pending marker: written before HEAD moves, cleared only when settled.
# The traps make sure an interrupted or unsettled run says so loudly and
# leaves the marker for the next run to refuse on, instead of the next
# deploy silently building on an unknown state.
on_interrupt() { # $1 = exit code
    err "interrupted: $site may be mid-deploy (checkout $repo, unit $unit)."
    if [ "$pending_active" -eq 1 ]; then
        err "pending marker left at $pending_file; check HEAD and the unit, then remove it to proceed."
    fi
    exit "$1"
}
trap 'on_interrupt 130' INT
trap 'on_interrupt 143' TERM
on_exit() {
    if [ "$pending_active" -eq 1 ]; then
        err "not settled: pending marker left at $pending_file."
        err "the next deploy/rollback of $site will refuse until you check the checkout and unit and remove it."
    fi
}
trap on_exit EXIT

# All git mutations run with hooks disabled: a deploy must never execute
# code that arrived with the update before the health gate has passed.
git_repo() { git -C "$repo" -c core.hooksPath=/dev/null "$@"; }

head_sha() { git_repo rev-parse HEAD 2>/dev/null; }

check_branch() {
    # The live checkout sits on main (or detached after a manual checkout).
    # Deploying from a work branch would fast-forward/reset that branch.
    local branch
    branch="$(git_repo symbolic-ref --short -q HEAD 2>/dev/null || echo DETACHED)"
    if [ "$branch" != "main" ] && [ "$branch" != "DETACHED" ]; then
        err "stopping: $repo is on branch '$branch', not main."
        err "switch the live checkout back to main yourself, then re-run."
        return 1
    fi
}

check_clean_tracked() {
    local dirty
    dirty="$(git_repo status --porcelain --untracked-files=no 2>/dev/null)" || {
        err "cannot read git status in $repo"; return 1; }
    if [ -n "$dirty" ]; then
        err "stopping: uncommitted changes to tracked files in $repo:"
        err "$dirty"
        err "commit, stash or discard them yourself, then re-run."
        return 1
    fi
}

check_no_hidden_changes() {
    # assume-unchanged (lowercase tag in ls-files -v) and skip-worktree
    # (S) hide local edits from `git status`, so the clean check above
    # cannot see them and a merge/reset could clobber them silently.
    local listing flagged
    listing="$(git_repo ls-files -v 2>/dev/null)" || {
        err "cannot list index flags in $repo"; return 1; }
    flagged="$(printf '%s\n' "$listing" | grep -E '^[a-zS] ' || true)"
    if [ -n "$flagged" ]; then
        err "stopping: assume-unchanged / skip-worktree files in $repo hide changes from git status:"
        err "$flagged"
        err "clear them yourself (git update-index --no-assume-unchanged / --no-skip-worktree <file>), then re-run."
        return 1
    fi
}

# Re-run immediately before every merge/reset: the tree can change while
# a fetch or a health gate is in flight (another shell, an editor, a
# collector writing into the checkout).
pre_mutation_check() {
    check_clean_tracked && check_branch && check_no_hidden_changes
}

check_no_pending() {
    if [ -e "$pending_file" ]; then
        err "stopping: $pending_file exists — a previous deploy/rollback of $site did not settle:"
        err "$(cat "$pending_file" 2>/dev/null)"
        err "check the checkout HEAD and $unit health yourself; if they are as intended, remove the marker and re-run."
        return 1
    fi
}

write_state_file() { # $1 = file, $2 = content
    mkdir -p "$STATE_DIR" || return 1
    local tmp="$1.tmp.$$"
    printf '%s\n' "$2" > "$tmp" && mv -- "$tmp" "$1"
}

record_previous() { # $1 = sha to roll back to; call only after HEAD moved
    write_state_file "$state_file" "$1"
}

write_pending() { # $1 = from sha, $2 = to sha, $3 = label
    write_state_file "$pending_file" "site=$site
label=$3
from=$1
to=$2
unit=$unit
repo=$repo" || return 1
    pending_active=1
}

clear_pending() {
    rm -f -- "$pending_file"
    pending_active=0
}

read_previous() {
    local sha=""
    [ -f "$state_file" ] && sha="$(tr -d '[:space:]' < "$state_file")"
    case "$sha" in
        *[!0-9a-f]*|"") return 1 ;;
    esac
    [ "${#sha}" -ge 7 ] || return 1
    printf '%s\n' "$sha"
}

probe() { # $1 = url; success = exactly HTTP 200, no redirect followed,
          # and the body matches this site's anchored pattern.
    local raw code body
    raw="$(curl -sS --max-time "$CURL_TIMEOUT" -w '\n%{http_code}' "$1" 2>/dev/null)" || return 1
    code="${raw##*$'\n'}"
    body="${raw%$'\n'*}"
    [ "$code" = "200" ] || return 1
    [[ $body =~ $expect ]]
}

# Streamlit sites serve their link-preview tags / first-screen shell only after
# a session has run site_polish.apply() in the new process (ops/warm_shell.py).
# Health "ok" alone therefore proves nothing about what the first visitor sees:
# after health passes, warm one loopback session and require the marker in the
# served page. Failure fails the gate (and so auto-rolls-back a deploy): a site
# whose shell never installs is serving blank pages to first visitors/crawlers.
# Non-Streamlit sites have no marker and skip this. The units also warm
# best-effort via ExecStartPost, covering crash/health-timer restarts; this gate
# is the one that must not pass silently.
warm_gate() {
    [ -n "$warm_marker" ] || return 0
    log "warming $site shell on 127.0.0.1:$port (marker: $warm_marker)"
    # Public raw-fetch proof too, not just loopback: a warmed origin behind a
    # stale edge cache still serves first visitors the blank page (observed
    # 2026-12-29). Public retries cover the ~120s static-HTML cache TTL.
    # shellcheck disable=SC2086 # WARM_CMD is a fixed command plus args, by design
    if $WARM_CMD --port "$port" --marker "$warm_marker" \
            --public-url "https://$host/" --deadline 210; then
        log "shell verified: $site serves '$warm_marker' locally and publicly"
        return 0
    fi
    err "shell FAILED: $site does not serve '$warm_marker' after warming;"
    err "first visitors/crawlers would get Streamlit's blank page."
    return 1
}

health_gate() { # local first, then public; retries cover slow starts
    local attempt
    for attempt in $(seq 1 "$HEALTH_ATTEMPTS"); do
        if probe "$local_url" && probe "$public_url"; then
            log "health ok: $local_url and $public_url (attempt $attempt/$HEALTH_ATTEMPTS)"
            warm_gate
            return $?
        fi
        [ "$attempt" -lt "$HEALTH_ATTEMPTS" ] && sleep "$HEALTH_DELAY"
    done
    err "health FAILED after $HEALTH_ATTEMPTS attempts: $local_url / $public_url"
    return 1
}

unit_state() { # $1 = unit; prints MainPID=… and ActiveEnterTimestamp=… lines
    systemctl --user show "$1" -p MainPID -p ActiveEnterTimestamp 2>/dev/null
}

state_value() { # $1 = unit_state output, $2 = property name
    printf '%s\n' "$1" | sed -n "s/^$2=//p" | head -n 1
}

restart_unit() { # $1 = unit to restart and verify
    local target="$1" before after before_pid before_enter after_pid after_enter i poll_sleep
    before="$(unit_state "$target")" || { err "cannot read state of $target before restart"; return 1; }
    before_pid="$(state_value "$before" MainPID)"
    before_enter="$(state_value "$before" ActiveEnterTimestamp)"
    [ -n "$before_pid" ] || { err "cannot read MainPID of $target before restart"; return 1; }
    log "restarting $target (MainPID $before_pid)"
    systemctl --user restart "$target" || return 1
    # The restart must be real: a new MainPID (or, if the PID was reused,
    # a new ActiveEnterTimestamp). Otherwise the health gate would be
    # probing the old process and proving nothing about the new code.
    poll_sleep=1
    [ "$HEALTH_DELAY" = "0" ] && poll_sleep=0
    for i in 1 2 3 4 5; do
        after="$(unit_state "$target")" || after=""
        after_pid="$(state_value "$after" MainPID)"
        after_enter="$(state_value "$after" ActiveEnterTimestamp)"
        if [ -n "$after_pid" ] && [ "$after_pid" != "0" ] && \
           { [ "$after_pid" != "$before_pid" ] || \
             { [ -n "$after_enter" ] && [ "$after_enter" != "$before_enter" ]; }; }; then
            log "restart verified: $target MainPID $before_pid -> $after_pid, ActiveEnterTimestamp '${before_enter:-none}' -> '${after_enter:-none}'"
            return 0
        fi
        [ "$i" -lt 5 ] && sleep "$poll_sleep"
    done
    err "restart of $target did not change MainPID ($before_pid) or ActiveEnterTimestamp ('${before_enter:-none}'); refusing to trust the old process's health."
    return 1
}

# Companion units that run the same checkout beside a site and must load
# the deployed code too. Only supermarkets has one (its background-jobs
# loop); it is restarted after the site unit, with the same verified-
# restart gate. Not installed yet = warn and continue (the app process
# still runs the loop itself then); installed but failing = deploy fails.
companion_unit=""
[ "$site" = "supermarkets" ] && companion_unit="ziondata-supermarkets-jobs.service"

restart_site_units() {
    restart_unit "$unit" || return 1
    [ -n "$companion_unit" ] || return 0
    local load_state
    load_state="$(systemctl --user show "$companion_unit" -p LoadState 2>/dev/null | sed -n 's/^LoadState=//p' | head -n 1)"
    if [ "$load_state" != "loaded" ]; then
        log "note: $companion_unit is not installed (LoadState '${load_state:-unknown}'); the app process runs the jobs loop itself."
        return 0
    fi
    restart_unit "$companion_unit"
}

# Move the checkout to $1, record $2 as the rollback point (only after
# the reset succeeds), restart, health-check. Used for rollback paths.
# Returns 4 if the pre-reset re-check stops it, 1 on other failure.
checkout_restart_health() { # $1 = target sha, $2 = from sha, $3 = label
    pre_mutation_check || return 4
    write_pending "$2" "$1" "$3" || { err "$3: cannot write $pending_file"; return 1; }
    log "$3: moving $repo from $2 to $1"
    git_repo reset --hard "$1" >/dev/null || { err "$3: git reset failed; rollback point left unchanged"; return 1; }
    record_previous "$2" || { err "$3: reset done but cannot write $state_file"; return 1; }
    restart_site_units || { err "$3: restart of $unit failed or was not verified"; return 1; }
    health_gate
}

if [ "$dry_run" -eq 1 ]; then
    log "dry run: $mode $site"
    log "  repo:        $repo"
    log "  unit:        $unit (only this unit would restart${companion_unit:+, plus companion $companion_unit if installed}; MainPID/ActiveEnterTimestamp must change)"
    log "  health:      $local_url then $public_url (exactly HTTP 200, no redirects, anchored body marker; up to $HEALTH_ATTEMPTS tries, ${HEALTH_DELAY}s apart)"
    [ -n "$warm_marker" ] && log "  shell warm:  ops/warm_shell.py on 127.0.0.1:$port must verify '$warm_marker' in the served page, else the gate fails"
    log "  state file:  $state_file (written only after HEAD actually changes)"
    log "  pending:     $pending_file (written before HEAD moves, cleared only when healthy/settled)"
    if [ "$mode" = "deploy" ]; then
        log "  would: git fetch origin, refuse local commits, re-check the tree is clean,"
        log "         git merge --ff-only origin/main, record the previous HEAD,"
        log "         restart, health-check, auto-rollback on failure."
        log "         Already at origin/main = no-op: restart + health only,"
        log "         recorded rollback point preserved."
    else
        log "  would: read the recorded previous commit, re-check the tree is clean,"
        log "         reset to it, record where it came from, restart, health-check"
    fi
    log "  note:        shared checkout (except busmap) — other units load this code"
    log "               at their next restart, incl. ziondata-health.timer restarts."
    [ -d "$repo" ] || { err "repo not found: $repo"; exit 4; }
    check_no_pending || exit 4
    pre_mutation_check || exit 4
    log "  current HEAD: $(head_sha)"
    log "dry run only: nothing changed."
    exit 0
fi

# --- lock: one deploy at a time, across all sites ---------------------------
mkdir -p "$STATE_DIR" || { err "cannot create $STATE_DIR"; exit 1; }
exec 9>"$LOCK_FILE" || { err "cannot open lock file $LOCK_FILE"; exit 1; }
if ! flock -n 9; then
    err "another deploy holds $LOCK_FILE; wait for it to finish."
    exit 3
fi

[ -d "$repo" ] || { err "repo not found: $repo"; exit 4; }
check_no_pending || exit 4
pre_mutation_check || exit 4
current="$(head_sha)" || { err "cannot read HEAD in $repo"; exit 4; }
[ -n "$current" ] || { err "cannot read HEAD in $repo"; exit 4; }

if [ "$mode" = "rollback" ]; then
    target="$(read_previous)" || {
        err "no recorded previous commit for $site in $state_file; nothing to roll back to."
        exit 4
    }
    git_repo cat-file -e "$target^{commit}" 2>/dev/null || {
        err "recorded commit $target is not in $repo; fetch it or fix $state_file."
        exit 4
    }
    if [ "$target" = "$current" ]; then
        # No-op rollback: restart and check, but do not rewrite the
        # rollback point and do not reset anything.
        log "$site is already at the recorded commit $current; restarting and checking, rollback point preserved."
        if restart_site_units && health_gate; then
            log "rollback ok (no-op): $site at $current"
            exit 0
        fi
        err "rollback (no-op) of $site at $current did not become healthy; see ops/runbooks/site-down.md."
        exit 1
    fi
    checkout_restart_health "$target" "$current" "rollback $site"
    rc=$?
    if [ "$rc" -eq 0 ]; then
        clear_pending
        log "rollback ok: $site at $target (run again with --rollback to return to $current)"
        exit 0
    fi
    [ "$rc" -eq 4 ] && exit 4
    err "rollback of $site to $target did not become healthy."
    err "see ops/runbooks/site-down.md; state file records $current (written after the reset)."
    exit 1
fi

# --- deploy -----------------------------------------------------------------
log "deploy $site: repo=$repo unit=$unit current=$current"

if ! git_repo fetch origin; then
    err "git fetch failed; nothing changed, $unit not restarted."
    exit 1
fi

# Local commits or divergence: HEAD must be an ancestor of origin/main.
if ! git_repo merge-base --is-ancestor HEAD origin/main; then
    err "stopping: $repo has local commits or has diverged from origin/main."
    err "push or discard them yourself; this script only fast-forwards."
    exit 4
fi

target="$(git_repo rev-parse origin/main 2>/dev/null)" || {
    err "cannot read origin/main in $repo"; exit 4; }
[ -n "$target" ] || { err "cannot read origin/main in $repo"; exit 4; }

if [ "$target" = "$current" ]; then
    # No-op deploy: nothing to merge, so the recorded rollback point
    # must survive. Restart + health only; on failure there is no new
    # code to roll back from, so say so instead of resetting.
    log "already at origin/main ($current); no-op deploy — restarting $unit, recorded rollback point preserved."
    if restart_site_units && health_gate; then
        log "deploy ok (no-op): $site at $current, healthy locally and at https://$host/"
        exit 0
    fi
    err "no-op deploy of $site at $current failed restart/health; code unchanged, rollback point preserved."
    err "follow ops/runbooks/site-down.md (check the unit, its log, and the tunnel)."
    exit 1
fi

# Re-check immediately before the merge: the tree may have changed
# during the fetch.
pre_mutation_check || exit 4

write_pending "$current" "$target" "deploy $site" || {
    err "cannot write $pending_file; nothing changed."; exit 1; }

if ! git_repo merge --ff-only origin/main >/dev/null; then
    # A failed fast-forward leaves HEAD where it was; verify that
    # before clearing the pending marker. The rollback point has not
    # been touched either way.
    if [ "$(head_sha)" = "$current" ]; then
        clear_pending
        err "fast-forward to origin/main failed; HEAD unchanged at $current, nothing restarted, rollback point preserved."
    else
        err "fast-forward to origin/main failed and HEAD moved; nothing restarted."
    fi
    exit 1
fi
new_head="$(head_sha)"
if [ "$new_head" != "$target" ]; then
    err "merge reported success but HEAD is $new_head, not origin/main $target; nothing restarted."
    exit 1
fi
log "updated $current -> $new_head"

# HEAD has actually changed: now, and only now, record where to go back to.
deploy_failed=""
if record_previous "$current"; then
    log "recorded previous HEAD $current in $state_file"
else
    deploy_failed="cannot write rollback point $state_file"
    err "$deploy_failed; treating the deploy as failed."
fi

if [ -z "$deploy_failed" ] && restart_site_units && health_gate; then
    clear_pending
    log "deploy ok: $site at $new_head, healthy locally and at https://$host/"
    log "roll back with: ops/deploy.sh $site --rollback"
    exit 0
fi

err "deploy of $site failed (${deploy_failed:-restart/health gate}); auto-rolling back to $current"
if checkout_restart_health "$current" "$new_head" "auto-rollback $site"; then
    clear_pending
    err "auto-rollback ok: $site is back at $current and healthy."
    err "the new commit $new_head was NOT left running; investigate before retrying."
    err "state file now records $new_head, so --rollback would toggle forward to it."
    exit 1
fi
err "AUTO-ROLLBACK ALSO UNHEALTHY: $site, $unit, health still failing or rollback stopped."
err "follow ops/runbooks/site-down.md now (check the unit, its log, and the tunnel)."
exit 1
