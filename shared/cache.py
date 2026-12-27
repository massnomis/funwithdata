"""Cache for the shared server and its clients.

Memory always. Redis too when REDIS_URL is set and the redis package is installed. A Redis
error switches Redis off for RETRY_S seconds, and memory answers meanwhile, so a Redis outage
never fails a request.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from typing import Any

PREFIX = "fw:"
RETRY_S = 30.0


class MemoryCache:
    """Small LRU with optional per-key expiry. Thread-safe."""

    def __init__(self, max_items: int = 512) -> None:
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_items

    def get(self, key: str) -> Any | None:
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            expires, value = hit
            if expires and expires < time.monotonic():
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        expires = time.monotonic() + ttl if ttl else 0.0
        with self._lock:
            self._items[key] = (expires, value)
            self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class Cache:
    """Memory first, Redis behind it when it is up. Values must be JSON-serialisable for Redis."""

    def __init__(self, redis_url: str | None = None, client: Any | None = None) -> None:
        self.memory = MemoryCache()
        self._url = redis_url
        self._client = client
        self._down_until = 0.0

    def _redis(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self._url or time.monotonic() < self._down_until:
            return None
        try:
            import redis  # optional; not installed in every venv

            client = redis.Redis.from_url(self._url, socket_timeout=0.5, socket_connect_timeout=0.5)
            client.ping()
        except Exception:  # missing package, bad URL, Redis down: all mean "memory only"
            self._down_until = time.monotonic() + RETRY_S
            return None
        self._client = client
        return client

    @property
    def redis_up(self) -> bool:
        return self._redis() is not None

    def _off(self) -> None:
        self._client = None
        self._down_until = time.monotonic() + RETRY_S

    def get(self, key: str) -> Any | None:
        hit = self.memory.get(key)
        if hit is not None:
            return hit
        client = self._redis()
        if client is None:
            return None
        try:
            raw = client.get(PREFIX + key)
        except Exception:
            self._off()
            return None
        if raw is None:
            return None
        try:
            value = json.loads(raw)
        except (ValueError, TypeError):
            # Corrupt/foreign value: fail open as a miss, never break the request.
            try:
                client.delete(PREFIX + key)
            except Exception:
                self._off()
            return None
        self.memory.set(key, value, ttl=RETRY_S)
        return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        self.memory.set(key, value, ttl=ttl)
        client = self._redis()
        if client is None:
            return
        try:
            client.set(PREFIX + key, json.dumps(value), ex=int(ttl) if ttl else None)
        except Exception:
            self._off()


_shared: Cache | None = None


def get_cache() -> Cache:
    """The process-wide cache. Redis comes from REDIS_URL, read on first use."""
    global _shared
    if _shared is None:
        _shared = Cache(redis_url=os.environ.get("REDIS_URL") or None)
    return _shared
