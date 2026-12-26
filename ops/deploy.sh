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
#   flights flights-api planes
#
# Safety properties:
#   - Refuses to run with uncommitted changes to tracked files, or when the
#     checkout has local commits / has diverged from origin/main.
#   - Updates are fast-forward only (git merge --ff-only origin/main).
#   - The previous HEAD is recorded outside the repo before updating:
#     ${DEPLOY_STATE_DIR:-~/.local/state/funwithdata-deploy}/<site>.previous
#   - Only the one named unit is restarted. A lock file stops two deploys
#     (of any site, since most share one checkout) running at once.
#   - busmap runs from its own checkout (~/bus-map-prototype); every other
#     site deploys the shared ~/funwithdata checkout but restarts only its
#     own unit. Deploying one site therefore also updates the code the
#     other units will pick up at their next restart.
#
# Overrides (mainly for tests): DEPLOY_REPO_DIR, DEPLOY_BUSMAP_REPO_DIR,
# DEPLOY_STATE_DIR, DEPLOY_LOCK_FILE, DEPLOY_HEALTH_ATTEMPTS,
# DEPLOY_HEALTH_DELAY (seconds between tries), DEPLOY_CURL_TIMEOUT.
#
# Exit codes: 0 ok · 1 deploy/rollback failed (auto-rollback attempted
# where applicable) · 2 usage / refused site · 3 another deploy holds
# the lock · 4 preflight stop (dirty tree, local commits, bad state).

set -uo pipefail
export GIT_TERMINAL_PROMPT=0

REPO_DIR="${DEPLOY_REPO_DIR:-$HOME/funwithdata}"
BUSMAP_REPO_DIR="${DEPLOY_BUSMAP_REPO_DIR:-$HOME/bus-map-prototype}"
STATE_DIR="${DEPLOY_STATE_DIR:-$HOME/.local/state/funwithdata-deploy}"
LOCK_FILE="${DEPLOY_LOCK_FILE:-$STATE_DIR/deploy.lock}"
HEALTH_ATTEMPTS="${DEPLOY_HEALTH_ATTEMPTS:-12}"
HEALTH_DELAY="${DEPLOY_HEALTH_DELAY:-5}"
CURL_TIMEOUT="${DEPLOY_CURL_TIMEOUT:-10}"

SITES="hub buses busmap supermarkets supermarket2 mapping nadlan nadlan2 flights flights-api planes"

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

# site -> unit, port, health path, public host, expected body substring.
# Health paths follow ops/health_check.py and ops/systemd/ziondata-health.service:
# Streamlit answers /_stcore/health with "ok"; hub/planes/flights-api answer
# /api/health with {"ok": true}; nadlan2 is a static server and busmap's
# live unit is probed at /; supermarket2 is gated on /api/pipeline answering
# (liveness only — a stale pipeline is a data problem, not a deploy failure,
# and ops/data_freshness.py already alerts on it).
unit=""; port=""; health_path=""; host=""; expect=""; repo="$REPO_DIR"
case "$site" in
    hub)          unit="ziondata-hub.service";          port=8790; health_path="/api/health";    host="ziondata.link";            expect='"ok": true' ;;
    buses)        unit="ziondata-buses.service";        port=8720; health_path="/_stcore/health"; host="bus.ziondata.link";        expect="ok" ;;
    busmap)       unit="ziondata-busmap.service";       port=8795; health_path="/";              host="bus2.ziondata.link";       repo="$BUSMAP_REPO_DIR" ;;
    supermarkets) unit="ziondata-supermarkets.service"; port=8730; health_path="/_stcore/health"; host="supermarkets.ziondata.link"; expect="ok" ;;
    supermarket2) unit="ziondata-supermarket2.service"; port=8800; health_path="/api/pipeline";  host="supermarket2.ziondata.link" ;;
    mapping)      unit="ziondata-mapping-aliyah.service"; port=8740; health_path="/_stcore/health"; host="mappingaliya.ziondata.link"; expect="ok" ;;
    nadlan)       unit="nadlan.service";                port=8760; health_path="/_stcore/health"; host="nadlan.ziondata.link";     expect="ok" ;;
    nadlan2)      unit="ziondata-nadlan2.service";      port=8785; health_path="/";              host="nadlan2.ziondata.link" ;;
    flights)      unit="ziondata-flights.service";      port=8770; health_path="/_stcore/health"; host="flights.ziondata.link";    expect="ok" ;;
    flights-api)  unit="ziondata-flights-api.service";  port=8765; health_path="/api/health";    host="flights.ziondata.link";    expect='"ok": true' ;;
    planes)       unit="ziondata-planes.service";       port=8750; health_path="/api/health";    host="planes.ziondata.link";     expect='"ok": true' ;;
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

log() { printf '%s\n' "$*"; }
err() { printf '%s\n' "$*" >&2; }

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

record_previous() { # $1 = sha to roll back to
    mkdir -p "$STATE_DIR" || return 1
    local tmp="$state_file.tmp.$$"
    printf '%s\n' "$1" > "$tmp" && mv -- "$tmp" "$state_file"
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

probe() { # $1 = url; success = HTTP 200 (curl -f) and expected substring
    local body
    body="$(curl -fsS --max-time "$CURL_TIMEOUT" "$1" 2>/dev/null)" || return 1
    if [ -n "$expect" ]; then
        case "$body" in *"$expect"*) ;; *) return 1 ;; esac
    fi
}

health_gate() { # local first, then public; retries cover slow starts
    local attempt
    for attempt in $(seq 1 "$HEALTH_ATTEMPTS"); do
        if probe "$local_url" && probe "$public_url"; then
            log "health ok: $local_url and $public_url (attempt $attempt/$HEALTH_ATTEMPTS)"
            return 0
        fi
        [ "$attempt" -lt "$HEALTH_ATTEMPTS" ] && sleep "$HEALTH_DELAY"
    done
    err "health FAILED after $HEALTH_ATTEMPTS attempts: $local_url / $public_url"
    return 1
}

restart_unit() {
    log "restarting $unit (only this unit)"
    systemctl --user restart "$unit"
}

# Move the checkout to $1, restart, health-check. Used for rollback paths.
checkout_restart_health() { # $1 = target sha, $2 = label
    log "$2: moving $repo to $1"
    git_repo reset --hard "$1" >/dev/null || { err "$2: git reset failed"; return 1; }
    restart_unit || { err "$2: restart of $unit failed"; return 1; }
    health_gate
}

if [ "$dry_run" -eq 1 ]; then
    log "dry run: $mode $site"
    log "  repo:        $repo"
    log "  unit:        $unit (only this unit would restart)"
    log "  health:      $local_url then $public_url (up to $HEALTH_ATTEMPTS tries, ${HEALTH_DELAY}s apart)"
    log "  state file:  $state_file"
    if [ "$mode" = "deploy" ]; then
        log "  would: record current HEAD, git fetch origin, refuse local commits,"
        log "         git merge --ff-only origin/main, restart, health-check,"
        log "         auto-rollback to the recorded HEAD on failure"
    else
        log "  would: read the recorded previous commit, reset to it, restart, health-check"
    fi
    [ -d "$repo" ] || { err "repo not found: $repo"; exit 4; }
    check_clean_tracked || exit 4
    check_branch || exit 4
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
check_clean_tracked || exit 4
check_branch || exit 4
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
        log "$site is already at the recorded commit $current; restarting and checking anyway."
    fi
    # Record where we came from, so a second --rollback toggles forward.
    record_previous "$current" || { err "cannot write $state_file"; exit 1; }
    if checkout_restart_health "$target" "rollback $site"; then
        log "rollback ok: $site at $target (run again with --rollback to return to $current)"
        exit 0
    fi
    err "rollback of $site to $target did not become healthy."
    err "see ops/runbooks/site-down.md; state file now records $current."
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

# Record the rollback target only once the deploy is known to proceed,
# so a stopped attempt cannot overwrite the last good rollback point.
record_previous "$current" || { err "cannot write $state_file"; exit 1; }
log "recorded previous HEAD $current in $state_file"

if ! git_repo merge --ff-only origin/main >/dev/null; then
    err "fast-forward to origin/main failed; nothing restarted."
    exit 1
fi
new_head="$(head_sha)"
if [ "$new_head" = "$current" ]; then
    log "already at origin/main ($current); restarting $unit anyway."
else
    log "updated $current -> $new_head"
fi

if restart_unit && health_gate; then
    log "deploy ok: $site at $new_head, healthy locally and at https://$host/"
    log "roll back with: ops/deploy.sh $site --rollback"
    exit 0
fi

err "deploy of $site failed its health gate; auto-rolling back to $current"
if checkout_restart_health "$current" "auto-rollback $site"; then
    err "auto-rollback ok: $site is back at $current and healthy."
    err "the new commit $new_head was NOT left running; investigate before retrying."
    exit 1
fi
err "AUTO-ROLLBACK ALSO UNHEALTHY: $site at $current, $unit restarted, health still failing."
err "follow ops/runbooks/site-down.md now (check the unit, its log, and the tunnel)."
exit 1
