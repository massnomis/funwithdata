"""On-demand collection queue: scan/search never dead-ends.

Basket Map (supermarket2 + iOS) is read-only and only serves what the
shared cache holds. Before this queue, a barcode or word nobody had
collected yet was a 404 dead end ("search there now"), indistinguishable
from a product that does not exist.

Now a cache miss enqueues a collection request here (SQLite in the shared
cache folder, so it survives restarts of either process) and the API
answers 202 {"state": "collecting"}. The one jobs-owner process — the
single holder of the upstream token — drains the queue through the data
layer's existing refresh functions, which write the same cache files the
read-only API serves. Clients poll the same endpoint until it answers
with prices, or with a genuine not-found that is only recorded after
collection actually ran and the upstream said so.

Exactly once per request: claiming is a single UPDATE ... WHERE state IN
('queued','failed-due') under BEGIN IMMEDIATE, so two workers (or a
restart mid-collection, recovered by the stale-claim sweep) never collect
the same key twice at once. Dedupe is the primary key: a hundred scans of
one barcode are one request. Abuse bounds: queue depth cap, per-key
not-found cooldown, failure backoff with a small attempt cap.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

MAX_DEPTH = 200  # queued+collecting cap; beyond it enqueue reports "busy"
MAX_ATTEMPTS = 3
NOT_FOUND_COOLDOWN_SEC = 7 * 86400  # a proven not-found is not re-collected for a week
READY_FRESH_SEC = 4 * 3600  # matches TTL_PRICES: a ready answer this new needs no re-collect
STALE_CLAIM_SEC = 600  # a claim older than this belongs to a dead worker
RETRY_AFTER_SEC = 5

_BARCODE = re.compile(r"^\d{8,14}$")
_lock = threading.Lock()


def _db_path() -> str:
    override = os.environ.get("COLLECTION_QUEUE_DB", "").strip()
    if override:
        return override
    try:
        from config import CACHE_DIR

        base = CACHE_DIR
    except Exception:  # API process: same env the cache files use
        base = os.environ.get("SUPERMARKETS_CACHE_DIR", "").strip() or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "cache"
        )
    return os.path.join(base, "collection_queue.sqlite3")


def _connect() -> sqlite3.Connection:
    path = _db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS requests (
            key TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            value TEXT NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            next_retry_at REAL NOT NULL DEFAULT 0,
            note TEXT NOT NULL DEFAULT ''
        )"""
    )
    return conn


def normalise(kind: str, value: str) -> tuple[str, str] | None:
    """(key, stored value) or None when the request is not collectable."""
    value = " ".join(str(value or "").split())[:80]
    if kind == "barcode":
        if not _BARCODE.match(value):
            return None
        return f"barcode:{int(value)}", str(int(value))
    if kind == "term":
        if len(value) < 2:
            return None
        return f"term:{value.lower()}", value
    return None


def enqueue(kind: str, value: str, now: float | None = None) -> dict:
    """Record (or join) a collection request. Returns its public state.

    States: collecting (queued or being collected), ready (collected
    recently — caller should re-read the cache), not_found (collection
    ran and the upstream has no such product/term, inside cooldown),
    busy (queue full), invalid.
    """
    now = time.time() if now is None else now
    norm = normalise(kind, value)
    if norm is None:
        return {"state": "invalid", "retry_after": None}
    key, stored = norm
    with _lock, _connect() as conn:
        row = conn.execute("SELECT * FROM requests WHERE key=?", (key,)).fetchone()
        if row is not None:
            state, updated = row["state"], row["updated_at"]
            if state == "not_found" and now - updated < NOT_FOUND_COOLDOWN_SEC:
                return {"state": "not_found", "retry_after": None, "checked_at": updated}
            if state == "ready" and now - updated < READY_FRESH_SEC:
                return {"state": "ready", "retry_after": None, "checked_at": updated}
            if state in ("queued", "collecting"):
                return {"state": "collecting", "retry_after": RETRY_AFTER_SEC}
            # ready-but-stale, not_found past cooldown, or failed: requeue.
            conn.execute(
                "UPDATE requests SET state='queued', attempts=0, updated_at=?,"
                " next_retry_at=0, note='' WHERE key=?",
                (now, key),
            )
            return {"state": "collecting", "retry_after": RETRY_AFTER_SEC}
        depth = conn.execute(
            "SELECT COUNT(*) FROM requests WHERE state IN ('queued','collecting')"
        ).fetchone()[0]
        if depth >= MAX_DEPTH:
            return {"state": "busy", "retry_after": 60}
        conn.execute(
            "INSERT INTO requests (key, kind, value, state, created_at, updated_at)"
            " VALUES (?, ?, ?, 'queued', ?, ?)",
            (key, kind, stored, now, now),
        )
        log.info("collection queued: %s", key)
        return {"state": "collecting", "retry_after": RETRY_AFTER_SEC}


def status(kind: str, value: str) -> dict | None:
    norm = normalise(kind, value)
    if norm is None:
        return None
    with _lock, _connect() as conn:
        row = conn.execute("SELECT * FROM requests WHERE key=?", (norm[0],)).fetchone()
    if row is None:
        return None
    state = "collecting" if row["state"] in ("queued", "collecting") else row["state"]
    return {
        "state": state,
        "attempts": row["attempts"],
        "updated_at": row["updated_at"],
        "note": row["note"],
    }


def stats() -> dict:
    """Queue depth by state + last activity, for health/status surfaces."""
    try:
        with _lock, _connect() as conn:
            rows = conn.execute(
                "SELECT state, COUNT(*) AS n, MAX(updated_at) AS last"
                " FROM requests GROUP BY state"
            ).fetchall()
    except Exception as err:  # health must never fail because of the queue
        return {"error": str(err)}
    out = {r["state"]: r["n"] for r in rows}
    out["depth"] = out.get("queued", 0) + out.get("collecting", 0)
    lasts = [r["last"] for r in rows if r["last"]]
    out["last_activity_at"] = max(lasts) if lasts else None
    return out


def _claim(now: float) -> sqlite3.Row | None:
    """Atomically claim the oldest due request; recover stale claims."""
    with _lock, _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        # A worker that died mid-collection leaves 'collecting' behind;
        # after STALE_CLAIM_SEC it is claimable again (attempts still cap).
        conn.execute(
            "UPDATE requests SET state='queued' WHERE state='collecting'"
            " AND updated_at < ?",
            (now - STALE_CLAIM_SEC,),
        )
        row = conn.execute(
            "SELECT * FROM requests WHERE state='queued' AND next_retry_at<=?"
            " ORDER BY created_at LIMIT 1",
            (now,),
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        conn.execute(
            "UPDATE requests SET state='collecting', attempts=attempts+1,"
            " updated_at=? WHERE key=? AND state='queued'",
            (now, row["key"]),
        )
        conn.execute("COMMIT")
        return conn.execute("SELECT * FROM requests WHERE key=?", (row["key"],)).fetchone()


def _finish(key: str, state: str, note: str, now: float, retry_in: float = 0) -> None:
    with _lock, _connect() as conn:
        conn.execute(
            "UPDATE requests SET state=?, note=?, updated_at=?, next_retry_at=?"
            " WHERE key=?",
            (state, note[:200], now, now + retry_in if retry_in else 0, key),
        )


def process_next(
    collect_barcode: Callable[[int], str],
    collect_term: Callable[[str], str],
    now: float | None = None,
) -> dict | None:
    """Collect one queued request. Collectors return 'ready' or
    'not_found' and raise on upstream failure (retried with backoff,
    then 'failed' — never dressed up as not-found)."""
    now = time.time() if now is None else now
    row = _claim(now)
    if row is None:
        return None
    key, kind, value, attempts = row["key"], row["kind"], row["value"], row["attempts"]
    try:
        outcome = collect_barcode(int(value)) if kind == "barcode" else collect_term(value)
    except Exception as err:
        if attempts >= MAX_ATTEMPTS:
            _finish(key, "failed", f"{err.__class__.__name__}: {err}", now)
            log.warning("collection failed for good: %s (%s)", key, err)
            return {"key": key, "state": "failed"}
        backoff = 30 * (2 ** (attempts - 1))
        _finish(key, "queued", f"{err.__class__.__name__}: {err}", now, backoff)
        log.warning("collection retry %d for %s in %ds (%s)", attempts, key, backoff, err)
        return {"key": key, "state": "queued", "retry_in": backoff}
    state = "ready" if outcome == "ready" else "not_found"
    _finish(key, state, "", now)
    log.info("collection %s: %s", state, key)
    return {"key": key, "state": state}
