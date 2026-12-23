"""The meat and cheese word searches, read so that one bad upstream page does not lose the whole answer.

The data layer asks for three pages of 100 at once and fails if any of them does. The upstream
times out (504) on some of those pages: ones past the last row, and some large ones whose rows it
does return 20 at a time. So pages are read in order, stopping when `has_more` is false, and a
large page that fails is read again in small ones. Rows that still cannot be read are counted.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from ..bridge import data  # noqa: F401  (puts the data layer on the path)

log = logging.getLogger(__name__)

PAGE, SMALL, ROWS = 100, 20, 300  # 300 rows is what the data layer reads
TTL, RETRY = 6 * 3600, 300


class PagedSearch:
    def __init__(
        self,
        search: Callable[..., dict],  # (term, limit=, offset=) -> one upstream page
        original: Callable[[str], list],  # the data layer's search, for every other word
        terms: Callable[[], tuple],  # the words handled here
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._search, self._original, self._terms, self._clock = search, original, terms, clock
        self._kept: dict[str, tuple[float, list, int]] = {}  # term -> (until, rows, rows lost)
        self._locks: dict[str, threading.Lock] = {}

    def __call__(self, term: str) -> list:
        if term not in self._terms():
            return self._original(term)
        with self._locks.setdefault(term, threading.Lock()):
            kept = self._kept.get(term)
            if kept is None or self._clock() >= kept[0]:
                rows, lost = self._read(term)
                kept = self._kept[term] = (self._clock() + (RETRY if lost else TTL), rows, lost)
            return kept[1]

    def lost(self, term: str) -> int:
        """Rows of the last read that could not be fetched (at most: the upstream gives no total)."""
        kept = self._kept.get(term)
        return kept[2] if kept else 0

    def _read(self, term: str) -> tuple[list, int]:
        from osm_client import OSMError  # type: ignore[import-not-found]

        rows: list = []
        offset, size, small_until = 0, PAGE, 0
        while offset < ROWS:
            try:
                page = self._search(term, limit=size, offset=offset)
            except OSMError as err:
                if offset == 0:
                    raise  # nothing to work with
                if size == PAGE:
                    size, small_until = SMALL, offset + PAGE
                    continue
                log.warning(
                    "search rows from %d for a meat word could not be read: %s", offset, err
                )
                return rows, ROWS - offset
            rows.extend(page.get("items") or [])
            if not page.get("has_more"):
                break
            offset += size
            if size == SMALL and offset >= small_until:
                size = PAGE
        return rows, 0
