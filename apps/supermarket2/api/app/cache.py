"""A small in-process cache with a time limit, for answers that cost a lot to compute and repeat
(a basket priced at every store). Each worker process keeps its own copy; entries expire after
`ttl` seconds and the oldest are dropped past `maxsize`."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

MISS = object()


class TTLCache:
    def __init__(
        self, maxsize: int = 256, ttl: float = 600.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.maxsize = maxsize
        self.ttl = ttl
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return MISS
            stored_at, value = entry
            if self._clock() - stored_at > self.ttl:
                del self._items[key]
                return MISS
            self._items.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = (self._clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.maxsize:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def key_for(payload: Any) -> str:
    """A stable key for a JSON-like request: the same content gives the same key whatever the key order."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
