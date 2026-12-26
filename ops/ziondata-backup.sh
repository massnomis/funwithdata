#!/usr/bin/env bash
# ziondata-backup.sh — daily local backups for ziondata-core (Postgres) and
# the nadlan SQLite database. Runs in WSL as the normal user; no secrets in
# this script (pg_dump runs inside the db container and uses that
# container's own environment, which is never printed).
#
# Output: $BACKUP_ROOT/ziondata-core-YYYYMMDD-HHMMSS.dump (+ .sha256)
#         $BACKUP_ROOT/nadlan-YYYYMMDD-HHMMSS.sqlite     (+ .sha256)
# Retention: files matching only those patterns, only in $BACKUP_ROOT,
# older than $RETENTION_DAYS days, are deleted.
# Failure: marker $LOG_DIR/backup-FAILED, line appended to
# $LOG_DIR/alerts.log, exit status non-zero. Success clears the marker.
#
# NOTE: this is a same-PC backup. It does not replace an off-PC copy.

set -uo pipefail
umask 077

BACKUP_ROOT="${BACKUP_ROOT:-/mnt/d/ziondata-backups/daily}"
NADLAN_DB="${NADLAN_DB:-$HOME/funwithdata/apps/nadlan_prices/data/nadlan.sqlite}"
LOG_DIR="${LOG_DIR:-$HOME/run-logs}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
COMPOSE_PROJECT="${COMPOSE_PROJECT:-ziondata-core}"
DB_SERVICE="${DB_SERVICE:-db}"
MIN_FREE_KB="${MIN_FREE_KB:-2097152}"   # refuse to start under ~2 GiB free

LOG_FILE="$LOG_DIR/ziondata-backup.log"
FAILED_MARKER="$LOG_DIR/backup-FAILED"
ALERTS_LOG="$LOG_DIR/alerts.log"
TS="$(date +%Y%m%d-%H%M%S)"
FAILURES=0
TMP_FILES=()

mkdir -p "$LOG_DIR" || { echo "cannot create $LOG_DIR" >&2; exit 1; }

log() {
    printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" | tee -a "$LOG_FILE"
}

fail() {
    FAILURES=$((FAILURES + 1))
    log "ERROR: $*"
}

cleanup_tmp() {
    local f
    for f in "${TMP_FILES[@]:-}"; do
        [ -n "$f" ] && rm -f -- "$f"
    done
}
trap cleanup_tmp EXIT

# --- lock against overlap (a skipped run is not a failure) -----------------
exec 9>"$LOG_DIR/.ziondata-backup.lock" || { echo "cannot open lock file" >&2; exit 1; }
if ! flock -n 9; then
    log "another backup run holds the lock; skipping"
    exit 0
fi

# --- sanity -----------------------------------------------------------------
case "$BACKUP_ROOT" in
    ""|"/") echo "refusing unsafe BACKUP_ROOT='$BACKUP_ROOT'" >&2; exit 1 ;;
esac
log "backup run $TS started (root=$BACKUP_ROOT retention=${RETENTION_DAYS}d)"

if ! mkdir -p "$BACKUP_ROOT"; then
    fail "cannot create backup directory $BACKUP_ROOT"
fi

free_kb="$(df -Pk "$BACKUP_ROOT" 2>/dev/null | awk 'NR==2 {print $4}')"
if [ -n "$free_kb" ] && [ "$free_kb" -lt "$MIN_FREE_KB" ]; then
    fail "only ${free_kb}KB free on backup filesystem (minimum ${MIN_FREE_KB}KB)"
fi

write_sha256() {
    # $1 = file inside $BACKUP_ROOT; writes <file>.sha256 next to it.
    (cd "$BACKUP_ROOT" && sha256sum -- "$(basename -- "$1")") > "$1.sha256"
}

# --- 1. ziondata-core Postgres dump -----------------------------------------
backup_core() {
    local out="$BACKUP_ROOT/ziondata-core-$TS.dump"
    local tmp="$out.tmp" err="$out.err"
    TMP_FILES+=("$tmp" "$err")

    local cid
    cid="$(docker ps -q \
        --filter "label=com.docker.compose.project=$COMPOSE_PROJECT" \
        --filter "label=com.docker.compose.service=$DB_SERVICE" 2>>"$LOG_FILE" | head -n 1)"
    if [ -z "$cid" ]; then
        fail "core: no running container for compose project=$COMPOSE_PROJECT service=$DB_SERVICE"
        return
    fi

    # Credentials come from the container's own environment; nothing is
    # passed on this command line and the environment is never printed.
    if ! docker exec "$cid" sh -c 'exec pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
            > "$tmp" 2> "$err"; then
        fail "core: pg_dump failed: $(tail -n 3 "$err" 2>/dev/null | tr '\n' ' ')"
        return
    fi
    if [ ! -s "$tmp" ]; then
        fail "core: pg_dump produced an empty file"
        return
    fi
    # Integrity: the archive must be listable by the matching pg_restore.
    if ! docker exec -i "$cid" pg_restore --list < "$tmp" > /dev/null 2> "$err"; then
        fail "core: pg_restore --list failed on new dump: $(tail -n 3 "$err" 2>/dev/null | tr '\n' ' ')"
        return
    fi
    mv -- "$tmp" "$out" || { fail "core: cannot move dump into place"; return; }
    write_sha256 "$out" || { fail "core: sha256sum failed"; return; }
    log "core: OK $out ($(stat -c %s "$out") bytes, pg_restore --list verified)"
}

# --- 2. nadlan SQLite backup --------------------------------------------------
backup_nadlan() {
    local out="$BACKUP_ROOT/nadlan-$TS.sqlite"
    local tmp="$out.tmp"
    TMP_FILES+=("$tmp" "$tmp-wal" "$tmp-shm")

    if [ ! -f "$NADLAN_DB" ]; then
        fail "nadlan: source database not found at $NADLAN_DB"
        return
    fi

    if command -v sqlite3 > /dev/null 2>&1; then
        # Online backup API via the CLI; source opened read-only.
        case "$tmp" in
            *'"'*) fail "nadlan: unsafe character in backup path"; return ;;
        esac
        if ! sqlite3 -readonly "$NADLAN_DB" ".backup \"$tmp\"" 2>>"$LOG_FILE"; then
            fail "nadlan: sqlite3 .backup failed"
            return
        fi
        local check
        check="$(sqlite3 -readonly "$tmp" 'PRAGMA integrity_check;' 2>>"$LOG_FILE")"
        if [ "$check" != "ok" ]; then
            fail "nadlan: integrity_check returned: $check"
            return
        fi
    else
        # No sqlite3 CLI on this machine (verified 2026-12-24): use the
        # same online backup API through Python's standard library.
        if ! python3 - "$NADLAN_DB" "$tmp" >>"$LOG_FILE" 2>&1 <<'PYEOF'
import sqlite3, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
dst = sqlite3.connect(dst_path)
try:
    src.backup(dst)
    result = dst.execute("PRAGMA integrity_check").fetchone()[0]
finally:
    dst.close()
    src.close()
if result != "ok":
    print(f"nadlan integrity_check failed: {result}", file=sys.stderr)
    sys.exit(1)
PYEOF
        then
            fail "nadlan: python sqlite3 backup/integrity_check failed (see log)"
            return
        fi
    fi

    if [ ! -s "$tmp" ]; then
        fail "nadlan: backup produced an empty file"
        return
    fi
    rm -f -- "$tmp-wal" "$tmp-shm"
    mv -- "$tmp" "$out" || { fail "nadlan: cannot move backup into place"; return; }
    write_sha256 "$out" || { fail "nadlan: sha256sum failed"; return; }
    log "nadlan: OK $out ($(stat -c %s "$out") bytes, integrity_check ok)"
}

# Attempt both even if one fails, so a core outage does not skip nadlan.
if [ "$FAILURES" -eq 0 ]; then
    backup_core
    backup_nadlan
fi

# --- 3. retention: only our patterns, only in our folder ----------------------
if [ "$FAILURES" -eq 0 ]; then
    deleted="$(find "$BACKUP_ROOT" -maxdepth 1 -type f \
        \( -name 'ziondata-core-*.dump' -o -name 'ziondata-core-*.dump.sha256' \
           -o -name 'nadlan-*.sqlite'    -o -name 'nadlan-*.sqlite.sha256' \) \
        -mtime "+$RETENTION_DAYS" -print -delete 2>>"$LOG_FILE")"
    if [ -n "$deleted" ]; then
        log "retention: deleted $(printf '%s\n' "$deleted" | wc -l) file(s) older than ${RETENTION_DAYS}d:"
        printf '%s\n' "$deleted" | while IFS= read -r f; do log "retention:   $f"; done
    else
        log "retention: nothing older than ${RETENTION_DAYS}d to delete"
    fi
else
    log "retention: skipped because this run had failures"
fi

# --- result -------------------------------------------------------------------
if [ "$FAILURES" -gt 0 ]; then
    printf '%s backup run %s FAILED (%d error(s)); see %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$TS" "$FAILURES" "$LOG_FILE" > "$FAILED_MARKER"
    printf '%s BACKUP FAILED run=%s errors=%d log=%s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$TS" "$FAILURES" "$LOG_FILE" >> "$ALERTS_LOG"
    # Phone alert via the same hook the health checks use, if installed.
    if [ -x "$LOG_DIR/alert-hook.sh" ]; then
        printf '{"event":"backup-failed","site":"backup","detail":"%d error(s), log %s"}' \
            "$FAILURES" "$LOG_FILE" | timeout 10 "$LOG_DIR/alert-hook.sh" \
            backup-failed backup "$FAILURES error(s); see $LOG_FILE" \
            >> "$LOG_DIR/alert-hook.log" 2>&1 || true
    fi
    log "backup run $TS FAILED with $FAILURES error(s)"
    exit 1
fi

rm -f -- "$FAILED_MARKER"
log "backup run $TS finished OK"
exit 0
