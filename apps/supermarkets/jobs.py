"""
Background jobs: the wholesale market survey (Wholesale), the meat & cheese
collection (meat_cheese.py, about every 6 h, so Basket Map's read-only copy
never ages out), missing store locations (store_locations.py, once a day),
the produce prices (In season), the saved pipeline copy (chain-file
freshness, half-hourly), the aisle scan (Deals, basket aisles), the
saved basket price alerts (hourly) and the aisle best-seller sales (every
3 h), see alerts.py. Each job checks its own schedule, so the loop can
wake often. A lock file in cache/ keeps two processes (say, the app and a
manual run) from building the same thing at once.

The loop must not wait for a visitor: Streamlit only runs app.py when a
session arrives, so after a restart the collection used to sit idle until
someone opened the site. On the PC a dedicated unit
(ziondata-supermarkets-jobs.service) runs `python jobs.py` and owns the
loop from boot. Exactly one process owns it: start() takes a lifetime
flock (cache/.jobs-owner.lock); the app still calls start() on every
session, so if the jobs unit is down the app takes over as before, and
the unit's run_forever() retries until it can take the loop back.

No job may starve the ones behind it. Each gets a time budget, handed to
its refresh() as a deadline: the job checks it between stages, terms and
lookups and stops starting new work once it is used up (nothing is killed;
a call already in flight finishes under its own timeout). Failure backoff
is kept in cache/job_backoff.json, not just in memory, so a restart does
not immediately re-grind a job that just failed against a down upstream.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import threading
import time
from collections.abc import Iterator

import alerts
import catalog
import collection_queue
import data
import meat_cheese
import produce
import store_locations
import wholesale
from config import CACHE_DIR

log = logging.getLogger(__name__)

ALERTS_EVERY_SEC = 3600  # saved basket price alerts: hourly
PIPELINE_WARM_EVERY_SEC = 1800  # saved pipeline copy (chain-file freshness): half-hourly
PRUNE_EVERY_SEC = 86400  # bound the search/cross-chain disk cache: daily
# Per-job time budgets. Generous against a healthy run (each job only does
# real work when its own schedule says so); they exist so a job grinding
# against a failing upstream hands the loop back instead of holding it.
JOB_BUDGET_SEC = {
    "wholesale": 10 * 60,  # two small surveys; the history backfill resumes next check
    "meat_cheese": 30 * 60,
    "store_locations": 20 * 60,  # local fills, plus at most 40 geocode lookups
    "produce": 30 * 60,
    "catalog": 30 * 60,  # the slowest pass: search, pricing, then promotions
}
AISLES_BUDGET_SEC = 30 * 60
_started = False
_start_lock = threading.Lock()
_owner_file = None  # open file holding the lifetime owner flock, once taken
_alerts_ran = 0.0
_prune_ran = 0.0
_pipeline_warmed_at = 0.0


@contextlib.contextmanager
def file_lock(name: str) -> Iterator[bool]:
    """Yields True if this caller holds the lock. The kernel drops an flock when its
    process dies, so a restart in the middle of a job does not block the next one."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, f".{name}.lock"), "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        # Closing the file releases the lock. The file stays: removing it would let
        # two processes lock two different files of the same name.
        yield True


# ---------------------------------------------------------------------------
# Failure backoff, persisted across restarts
#
# A failed job waits 15 min, doubling to 6 h. The state lives in
# cache/job_backoff.json: in memory alone it reset on every restart, so a
# restart during an upstream outage immediately re-ran the failing job at
# full length. Starting a job writes a provisional entry (this attempt
# counted, retry after budget + backoff) which a success clears and a
# failure shortens to the plain backoff; if the process dies mid-job, the
# provisional entry is what paces the next start instead of a fresh grind.
# ---------------------------------------------------------------------------

BACKOFF_FIRST_SEC, BACKOFF_MAX_SEC = 15 * 60, 6 * 3600
BACKOFF_FILE_NAME = "job_backoff.json"
_failures: dict[str, int] = {}
_retry_at: dict[str, float] = {}
_backoff_lock = threading.Lock()
_backoff_loaded_path: str | None = None


def _backoff_path() -> str:
    return os.path.join(CACHE_DIR, BACKOFF_FILE_NAME)


def _read_backoff_file() -> dict[str, tuple[int, float]]:
    """{job: (failures, retry_at)} from disk; {} when missing or unreadable.
    Values are sanity-clamped so a corrupt file or a clock jump cannot park
    a job for longer than the longest legitimate wait."""
    try:
        with open(_backoff_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    latest = time.time() + BACKOFF_MAX_SEC + max(JOB_BUDGET_SEC.values())
    out: dict[str, tuple[int, float]] = {}
    for name, entry in raw.items():
        try:
            failures = int(entry["failures"])
            retry_at = float(entry["retry_at"])
        except (KeyError, TypeError, ValueError):
            continue
        if failures > 0:
            out[str(name)] = (min(failures, 20), min(retry_at, latest))
    return out


def _load_backoff_locked() -> None:
    """Adopt the persisted backoff once (again if the cache dir changed)."""
    global _backoff_loaded_path
    path = _backoff_path()
    if _backoff_loaded_path == path:
        return
    _backoff_loaded_path = path
    _failures.clear()
    _retry_at.clear()
    for name, (failures, retry_at) in _read_backoff_file().items():
        _failures[name] = failures
        _retry_at[name] = retry_at
        if retry_at > time.time():
            log.info(
                "%s job is in backoff from before the restart; next try in %d min",
                name,
                (retry_at - time.time()) // 60,
            )


def _persist_backoff_locked(changed: str) -> None:
    """Write the backoff state, merging entries another process saved for
    other jobs. Best effort: if the write fails the in-memory backoff still
    applies until the next restart."""
    for _ in range(40):  # the lock is only held for a small file write
        with file_lock("backoff") as mine:
            if not mine:
                time.sleep(0.05)
                continue
            disk = _read_backoff_file()
            for name in list(_failures):
                if name != changed and name not in disk:
                    # Another process cleared it (a success); do not resurrect it.
                    _failures.pop(name, None)
                    _retry_at.pop(name, None)
            for name, (failures, retry_at) in disk.items():
                if name != changed:
                    _failures[name] = failures
                    _retry_at[name] = retry_at
            payload = {
                name: {"failures": _failures[name], "retry_at": _retry_at[name]}
                for name in _failures
            }
            tmp = f"{_backoff_path()}.{os.getpid()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                os.replace(tmp, _backoff_path())
            except OSError as err:
                log.warning("could not save job backoff: %s", err)
            return
    log.warning("could not save job backoff: lock held by another process")


def _wait_sec(failures: int) -> int:
    return min(BACKOFF_MAX_SEC, BACKOFF_FIRST_SEC * 2 ** (failures - 1))


def _note_started(name: str, budget_sec: float) -> None:
    """Count this attempt and provisionally pace the next one, so dying
    mid-job does not reset the backoff. Cleared/shortened by the outcome."""
    with _backoff_lock:
        _load_backoff_locked()
        _failures[name] = _failures.get(name, 0) + 1
        _retry_at[name] = time.time() + budget_sec + _wait_sec(_failures[name])
        _persist_backoff_locked(name)


def _note_outcome(name: str, failed: bool) -> None:
    with _backoff_lock:
        _load_backoff_locked()
        if not failed:
            if name in _failures:
                _failures.pop(name, None)
                _retry_at.pop(name, None)
                _persist_backoff_locked(name)
            return
        # The attempt was counted at start; an outcome with no start (a
        # caller that bypassed run_once) counts as the first failure.
        _failures[name] = max(1, _failures.get(name, 0))
        wait = _wait_sec(_failures[name])
        _retry_at[name] = time.time() + wait
        _persist_backoff_locked(name)
        log.warning(
            "%s job failed %d time(s); next try in %d min", name, _failures[name], wait // 60
        )



def warm_pipeline_if_due(now: float | None = None) -> bool:
    """Refresh the saved pipeline copy from this always-on loop.

    The copy (cache/pipeline.json) carries each chain feed's newest
    price-file time; Basket Map and the freshness republish below read
    it. It used to be refreshed only by the Streamlit app's warmer
    thread, which starts on a visitor session: after a restart with no
    visitor the copy aged for 37 hours (2026-12-26 to 28) while the
    upstream pipeline was healthy and chain files were fresh, so every
    feed read Late/Stale. Returns True when a warm was attempted."""
    global _pipeline_warmed_at
    now = time.time() if now is None else now
    if now - _pipeline_warmed_at < PIPELINE_WARM_EVERY_SEC:
        return False
    _pipeline_warmed_at = now  # pace retries even when the upstream is down
    try:
        raw = data._pipeline_raw()
        if raw.get("_saved_at"):
            log.warning("pipeline warm: upstream slow, copy still saved at %s", raw["_saved_at"])
        else:
            log.info("pipeline copy refreshed: %s chain feeds", len(raw.get("chainStatuses") or []))
    except Exception:
        log.exception("pipeline warm failed; saved copy keeps serving")
    return True


def run_once() -> None:
    with _backoff_lock:
        _load_backoff_locked()
        # Adopt a later backoff another process saved since we loaded (say a
        # manual run just failed); never adopt an earlier one, so a failed
        # save here cannot shorten a wait.
        for name, (failures, retry_at) in _read_backoff_file().items():
            if retry_at > _retry_at.get(name, 0.0):
                _failures[name] = failures
                _retry_at[name] = retry_at
    # Wholesale first: it is quick, and the morning survey should show up
    # promptly. Meat & cheese next, ahead of the slower scans: Basket Map
    # refuses its copy once it is three days old, so this collection is the
    # one with a hard external deadline, while produce and catalog keep
    # serving their last files while they wait. Catalog, the slowest pass
    # on the loosest schedule (12 h), goes last. Meat keeps its place in
    # this loop rather than a thread of its own: a parallel thread would
    # compete with catalog and the aisles thread for the same upstream
    # (which is exactly what 504s), and the budgets bound its wait here.
    jobs = (
        ("wholesale", wholesale),
        ("meat_cheese", meat_cheese),
        ("store_locations", store_locations),
        ("produce", produce),
        ("catalog", catalog),
    )
    for name, module in jobs:
        if time.time() < _retry_at.get(name, 0.0):
            continue
        budget = JOB_BUDGET_SEC[name]
        started = time.monotonic()
        try:
            with file_lock(name) as mine:
                if mine:
                    _note_started(name, budget)
                    module.refresh(deadline=started + budget)
                    # the jobs report their own errors instead of raising them
                    status = getattr(module, "STATUS", None)
                    _note_outcome(name, getattr(status, "state", "") == "error")
                    elapsed = time.monotonic() - started
                    if elapsed > budget:
                        # Cooperative deadlines bound new work, not a call
                        # already in flight; make the overshoot visible.
                        log.warning(
                            "%s job overran its %d min budget by %d min",
                            name,
                            budget // 60,
                            (elapsed - budget) // 60,
                        )
        except Exception:  # keep the loop alive
            log.exception("%s job failed", name)
            _note_outcome(name, True)
    warm_pipeline_if_due()
    # Republish freshness.json each loop, even if no page view happened.
    try:
        chains, _stores = data._chains_and_stores()  # also calls _publish_chain_freshness
        log.info(
            "freshness republished: "
            + str(int(chains["is_live"].sum()) if "is_live" in chains.columns else 0)
            + " live chains"
        )
    except Exception:
        log.exception("freshness republish failed")


def run_alerts_if_due() -> None:
    """Saved basket price alerts, about once an hour. Nothing runs without a saved watch."""
    global _alerts_ran
    if time.time() - _alerts_ran < ALERTS_EVERY_SEC:
        return
    _alerts_ran = time.time()
    try:
        with file_lock("alerts") as mine:
            if mine:
                out = alerts.check_watches()
                log.info("basket alerts: %s", out)
    except Exception:  # keep the loop alive
        log.exception("alerts job failed")


def run_prune_if_due() -> None:
    """Delete search/cross-chain cache copies past their age/size bounds, about
    once a day, so the folder cannot grow without bound (see data.prune_disk_cache)."""
    global _prune_ran
    if time.time() - _prune_ran < PRUNE_EVERY_SEC:
        return
    _prune_ran = time.time()
    try:
        with file_lock("cache-prune") as mine:
            if mine:
                log.info("disk cache prune: %s", data.prune_disk_cache())
    except Exception:  # keep the loop alive
        log.exception("disk cache prune failed")


def _collection_loop() -> None:
    """Drain the on-demand collection queue (collection_queue.py).

    Basket Map scans/searches that miss the cache enqueue here instead of
    dead-ending; this process is the single upstream token holder, so it
    is the one collector. One request at a time, 5 s poll — a scan waits
    seconds, not for the next scheduled job. Failures back off inside the
    queue; this loop only dies with the process, and stale claims are
    recovered by the queue itself after a restart."""
    while True:
        try:
            done = collection_queue.process_next(data.collect_prices, data.collect_search)
            if done is None:
                time.sleep(5)
        except Exception:  # keep the loop alive
            log.exception("collection queue loop failed")
            time.sleep(15)


def _aisles_loop() -> None:
    """Prepare every aisle's best-seller sales (alerts.refresh_aisles) in its own thread,
    so a long run does not hold up the other jobs. The empty-basket sales view reads
    what this saves. Budgeted like the other jobs, so it stops competing for a
    failing upstream instead of grinding aisle after aisle."""
    time.sleep(60)  # after the store directory has loaded
    while True:
        try:
            with file_lock("aisles") as mine:
                if mine:
                    deadline = time.monotonic() + AISLES_BUDGET_SEC
                    log.info("aisle sales prepared: %s", alerts.refresh_aisles(deadline=deadline))
        except Exception:  # keep the loop alive
            log.exception("aisle sales job failed")
        time.sleep(alerts.AISLE_REFRESH_SEC)


def _take_owner_lock() -> bool:
    """Take the lifetime flock that makes this process the one jobs owner.

    Held until the process dies (the kernel drops it), so a crashed owner
    never blocks its replacement. False means another process — normally
    the ziondata-supermarkets-jobs unit — already runs the loop."""
    global _owner_file
    if _owner_file is not None:
        return True
    os.makedirs(CACHE_DIR, exist_ok=True)
    f = open(os.path.join(CACHE_DIR, ".jobs-owner.lock"), "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _owner_file = f
    return True


def start() -> bool:
    """Start the jobs threads if this process owns the loop.

    Returns False (and stays unstarted, so the next call retries) when
    another process owns it. The app calls this on every session, which
    is the takeover path if the dedicated jobs unit is down."""
    global _started
    with _start_lock:
        if _started:
            return True
        if not _take_owner_lock():
            log.info("background jobs already owned by another process; not starting")
            return False
        _started = True
    threading.Thread(target=_aisles_loop, name="aisle-sales", daemon=True).start()
    threading.Thread(target=_collection_loop, name="collection-queue", daemon=True).start()

    def loop() -> None:
        time.sleep(15)  # let the store directory load first
        while True:
            run_once()
            run_alerts_if_due()
            run_prune_if_due()
            time.sleep(900)

    threading.Thread(target=loop, name="osm-jobs", daemon=True).start()
    return True


def run_forever() -> None:
    """Own the loop from a dedicated process (the systemd jobs unit).

    If the app process took the loop first (say the unit was down and a
    visitor arrived), wait and take over once it lets go, so the loop
    ends up back in the unit that starts at boot with no visitor."""
    while not start():
        log.info("waiting to take over the background jobs loop")
        time.sleep(60)
    log.info("background jobs loop owned by this process")
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run_forever()
