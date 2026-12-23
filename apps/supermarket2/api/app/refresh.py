"""Keeps answers that take a minute or more to build.

The first caller waits; later callers get the kept answer at once, and an old one is rebuilt in the
background. A rebuild that fails, or comes back partial, never replaces a complete answer. With a
directory, complete answers are also written to disk, so a restart does not start from nothing.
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


class Keeper:
    def __init__(
        self,
        build: Callable[[str], tuple[dict, bool]],  # key -> (answer, partial)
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

    def get(self, key: str) -> dict:
        entry = self._usable(key)
        if entry is None:
            with self._lock(key):  # callers that arrive together share one build
                entry = self._usable(key) or self._make(key)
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
        value, partial = self._build(key)
        now = self._clock()
        old = self._usable(key)
        if partial and old and not old["partial"]:
            old["due"] = now + self.retry
            return old
        entry = {
            "value": value,
            "partial": partial,
            "built": now,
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
