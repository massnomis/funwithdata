"""Keeps answers that take a minute or more to build.

The first caller waits; later callers get the kept answer at once, and an old one is rebuilt in the
background. A rebuild that fails, or comes back partial, never replaces a complete answer. With a
directory, complete answers are also written to disk, so a restart does not start from nothing.

An answer is dated by its source, not by when it was assembled: a build may return the fetch time
of the oldest data it used, and that is what `generated_at` reports and what `max_stale` measures.
Rebuilding from the same old saved prices therefore never makes them look new, and once the source
is older than `max_stale` the answer is refused instead of shown with a false date.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class StaleAnswerError(RuntimeError):
    """The newest answer's source data is older than max_stale, so it is not shown at all."""


class Keeper:
    def __init__(
        self,
        # key -> (answer, partial) or (answer, partial, source_at epoch seconds | None)
        build: Callable[[str], tuple],
        ttl: float = 1800,
        retry: float = 300,  # wait this long after a failed or partial build
        max_stale: float = 24 * 3600,  # older than this is not shown at all
        directory: str | os.PathLike | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._build, self.ttl, self.retry, self.max_stale, self._clock = (
            build,
            ttl,
            retry,
            max_stale,
            clock,
        )
        self._dir = Path(directory) if directory else None
        self._entries: dict[str, dict[str, Any]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def busy(self, key: str) -> bool:
        return self._lock(key).locked()

    def clear(self) -> None:
        with self._guard:
            self._entries.clear()

    def _usable(self, key: str) -> dict | None:
        entry = self._entries.get(key) or self._read(key)
        if entry and self._clock() - entry["built"] <= self.max_stale:
            return entry
        return None

    def _too_old(self, entry: dict) -> bool:
        return self._clock() - entry["built"] > self.max_stale

    def get(self, key: str) -> dict:
        entry = self._usable(key)
        if entry is None:
            known = self._entries.get(key)
            if known is not None and self._too_old(known) and self._clock() < known["due"]:
                # A recent rebuild already found the source too old; refuse at once instead
                # of rebuilding on every request until the retry is due.
                raise StaleAnswerError(
                    f"{key}: source data is older than {self.max_stale / 3600:.0f} hours"
                )
            with self._lock(key):  # callers that arrive together share one build
                entry = self._usable(key) or self._make(key)
        if self._too_old(entry):
            # Even a just-rebuilt answer is refused when its source is too old: rebuilding
            # from stale saved data must not pass the guard that showing it would fail.
            raise StaleAnswerError(
                f"{key}: source data is older than {self.max_stale / 3600:.0f} hours"
            )
        refreshing = self._clock() >= entry["due"]
        if refreshing:
            self._start(key)
        at = datetime.fromtimestamp(entry["built"], UTC).isoformat()
        return {
            **entry["value"],
            "generated_at": at,
            "partial": entry["partial"],
            "refreshing": refreshing,
        }

    def _start(self, key: str) -> None:
        lock = self._lock(key)
        if not lock.acquire(blocking=False):
            return

        def run() -> None:
            try:
                self._make(key)
            except Exception as err:  # keep serving the old answer
                log.warning("rebuild of %s failed (%s: %s)", key, type(err).__name__, err)
                entry = self._entries.get(key)
                if entry:
                    entry["due"] = self._clock() + self.retry
            finally:
                lock.release()

        threading.Thread(target=run, daemon=True, name=f"rebuild-{key}").start()

    def _make(self, key: str) -> dict:
        built = self._build(key)
        value, partial = built[0], built[1]
        source_at = built[2] if len(built) > 2 else None
        now = self._clock()
        # Dated by the source fetch time when the build reports one; the rebuild schedule
        # still runs from now, so an old source is retried on the normal cadence.
        entry_built = source_at if source_at is not None else now
        old = self._usable(key)
        if old and (entry_built < old["built"] or (partial and not old["partial"])):
            # Never replace an answer with one built from older source data, and never
            # replace a complete answer with a partial one.
            old["due"] = now + self.retry
            return old
        entry = {
            "value": value,
            "partial": partial,
            "built": entry_built,
            "due": now + (self.retry if partial else self.ttl),
        }
        self._entries[key] = entry
        if not partial:
            self._write(key, entry)
        return entry

    def _read(self, key: str) -> dict | None:
        if not self._dir:
            return None
        try:
            saved = json.loads((self._dir / f"{key}.json").read_text(encoding="utf-8"))
            entry = {
                "value": dict(saved["value"]),
                "partial": False,
                "built": float(saved["built"]),
                "due": float(saved["built"]) + self.ttl,
            }
        except (OSError, ValueError, KeyError, TypeError):
            return None
        self._entries[key] = entry
        return entry

    def _write(self, key: str, entry: dict) -> None:
        if not self._dir:
            return
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp = self._dir / f"{key}.json.tmp"
            tmp.write_text(
                json.dumps({"built": entry["built"], "value": entry["value"]}), encoding="utf-8"
            )
            os.replace(tmp, self._dir / f"{key}.json")
        except (OSError, TypeError, ValueError) as err:
            log.warning("could not save %s (%s)", key, err)
