"""
Background jobs: the wholesale market survey (Wholesale), missing store locations
(store_locations.py, once a day), the produce prices (In season), the aisle scan
(Deals, basket aisles), the meat & cheese collection (meat_cheese.py, about every
6 h, so Basket Map's read-only copy never ages out), the saved basket price alerts
(hourly) and the aisle best-seller sales (every 3 h), see alerts.py. One thread per process; each job checks its own schedule, so
the loop can wake often. A lock file in cache/ keeps two processes (say, the
app and a manual run) from building the same thing at once.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import threading
import time
from collections.abc import Iterator

import alerts
import catalog
import data
import meat_cheese
import produce
import store_locations
import wholesale
from config import CACHE_DIR

log = logging.getLogger(__name__)

ALERTS_EVERY_SEC = 3600  # saved basket price alerts: hourly
PRUNE_EVERY_SEC = 86400  # bound the search/cross-chain disk cache: daily
_started = False
_start_lock = threading.Lock()
_alerts_ran = 0.0
_prune_ran = 0.0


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


BACKOFF_FIRST_SEC, BACKOFF_MAX_SEC = 15 * 60, 6 * 3600
_failures: dict[str, int] = {}
_retry_at: dict[str, float] = {}


def _note_outcome(name: str, failed: bool) -> None:
    if not failed:
        _failures.pop(name, None)
        _retry_at.pop(name, None)
        return
    _failures[name] = _failures.get(name, 0) + 1
    wait = min(BACKOFF_MAX_SEC, BACKOFF_FIRST_SEC * 2 ** (_failures[name] - 1))
    _retry_at[name] = time.time() + wait
    log.warning("%s job failed %d time(s); next try in %d min", name, _failures[name], wait // 60)


def run_once() -> None:
    # Wholesale first: it is quick, and the morning survey should show up promptly.
    jobs = (
        ("wholesale", wholesale),
        ("store_locations", store_locations),
        ("produce", produce),
        ("catalog", catalog),
        # Last: a cold meat collection is the slowest pass here, and nothing
        # else in the loop should wait behind it.
        ("meat_cheese", meat_cheese),
    )
    for name, module in jobs:
        if time.time() < _retry_at.get(name, 0.0):
            continue
        try:
            with file_lock(name) as mine:
                if mine:
                    module.refresh()
                    # the jobs report their own errors instead of raising them
                    status = getattr(module, "STATUS", None)
                    _note_outcome(name, getattr(status, "state", "") == "error")
        except Exception:  # keep the loop alive
            log.exception("%s job failed", name)
            _note_outcome(name, True)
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


def _aisles_loop() -> None:
    """Prepare every aisle's best-seller sales (alerts.refresh_aisles) in its own thread,
    so a long run does not hold up the other jobs. The empty-basket sales view reads
    what this saves."""
    time.sleep(60)  # after the store directory has loaded
    while True:
        try:
            with file_lock("aisles") as mine:
                if mine:
                    log.info("aisle sales prepared: %s", alerts.refresh_aisles())
        except Exception:  # keep the loop alive
            log.exception("aisle sales job failed")
        time.sleep(alerts.AISLE_REFRESH_SEC)


def start() -> None:
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_aisles_loop, name="aisle-sales", daemon=True).start()

    def loop() -> None:
        time.sleep(15)  # let the store directory load first
        while True:
            run_once()
            run_alerts_if_due()
            run_prune_if_due()
            time.sleep(900)

    threading.Thread(target=loop, name="osm-jobs", daemon=True).start()
