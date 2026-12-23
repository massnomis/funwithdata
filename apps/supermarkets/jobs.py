"""
Background jobs: the wholesale market survey (Wholesale), missing store locations
(store_locations.py, once a day), the produce prices (In season), the aisle scan
(Deals, basket aisles), the saved basket price alerts (hourly) and the aisle best-seller sales (every 3 h), see alerts.py. One thread per process; each job checks its own schedule, so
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
_retry_lock = threading.Lock()
_retry_pending: set[str] = set()


def _retry_jobs():
    return (("produce", produce), ("catalog", catalog))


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
        log.info(
            "freshness republished: "
            + str(int(chains["is_live"].sum()) if "is_live" in chains.columns else 0)
            + " live chains"
        )
    except Exception:
        log.exception("freshness republish failed")


def retry_failed() -> list[str]:
    """Start any background job showing an error again now, in its own thread.
    Safe from a page: never blocks, and skips jobs already running or locked elsewhere."""
    started = []
    for name, module in _retry_jobs():
        if module.STATUS.state != "error" or module.is_building():
            continue
        # Mark it before the thread starts: two rapid clicks must not queue two workers.
        with _retry_lock:
            if name in _retry_pending:
                continue
            _retry_pending.add(name)

        def run(name=name, module=module) -> None:
            try:
                with file_lock(name) as mine:
                    if mine:
                        module.refresh(force=True)
            except Exception:  # keep the page's Retry harmless
                log.exception("%s retry failed", name)
            finally:
                with _retry_lock:
                    _retry_pending.discard(name)

        threading.Thread(target=run, name=f"{name}-retry", daemon=True).start()
        started.append(name)
    return started


def retry_active(names: list[str] | None = None) -> bool:
    """True while a retry worker for these jobs is queued or running.
    `None` checks every retryable job, for a duplicate click that started nothing new."""
    for name, module in _retry_jobs():
        if names is not None and name not in names:
            continue
        if name in _retry_pending or module.is_building():
            return True
    return False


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
            time.sleep(900)

    threading.Thread(target=loop, name="osm-jobs", daemon=True).start()
