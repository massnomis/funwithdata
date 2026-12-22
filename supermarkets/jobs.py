"""
Background jobs: the wholesale market survey (Wholesale), missing store locations
(store_locations.py, once a day), the produce prices (In season), the aisle scan
(Deals, basket aisles) and the saved basket price alerts (hourly, alerts.py). One thread per process; each job checks its own schedule, so
the loop can wake often. A lock file in cache/ keeps two processes (say, the
app and a manual run) from building the same thing at once.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
import time
from collections.abc import Iterator

import alerts
import catalog
import data
import produce
import store_locations
import wholesale
from config import CACHE_DIR

log = logging.getLogger(__name__)

STALE_LOCK_SEC = 3 * 3600
ALERTS_EVERY_SEC = 3600  # saved basket price alerts: hourly
_started = False
_start_lock = threading.Lock()
_alerts_ran = 0.0


@contextlib.contextmanager
def file_lock(name: str) -> Iterator[bool]:
    path = os.path.join(CACHE_DIR, f".{name}.lock")
    try:
        if time.time() - os.path.getmtime(path) < STALE_LOCK_SEC:
            yield False
            return
    except OSError:
        pass
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        f.write(str(os.getpid()))
    try:
        yield True
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def run_once() -> None:
    # Wholesale first: it is quick, and the morning survey should show up promptly.
    jobs = (
        ("wholesale", wholesale),
        ("store_locations", store_locations),
        ("produce", produce),
        ("catalog", catalog),
    )
    for name, module in jobs:
        try:
            with file_lock(name) as mine:
                if mine:
                    module.refresh()
        except Exception:  # keep the loop alive
            log.exception("%s job failed", name)
    # Republish freshness.json each loop, even if no page view happened.
    try:
        chains, _stores = data._chains_and_stores()  # also calls _publish_chain_freshness
        log.info('freshness republished: ' + str(int(chains['is_live'].sum()) if 'is_live' in chains.columns else 0) + ' live chains')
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


def start() -> None:
    global _started
    with _start_lock:
        if _started:
            return
        _started = True

    def loop() -> None:
        time.sleep(15)  # let the store directory load first
        while True:
            run_once()
            run_alerts_if_due()
            time.sleep(900)

    threading.Thread(target=loop, name="osm-jobs", daemon=True).start()
