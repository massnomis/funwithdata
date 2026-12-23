"""Caches for upstream answers: Redis when REDIS_URL is set, otherwise memory in this process.

Redis: each value is stored as JSON under busmap:<namespace>:<key>, with the TTL as its expiry.
So every cached value must be JSON-friendly (dicts, lists, strings, numbers, booleans, None).

Memory: the same interface inside one process. Used when REDIS_URL is not set, and in tests.

A Redis error never breaks a request. The cache logs it once and loads the answer as if nothing
were cached. If Redis is unreachable when the server starts, memory is used for that run.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

import redis

_PREFIX = "busmap"
_warned: set[str] = set()


def _log_once(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        print(message, file=sys.stderr)


def _redis_call(fn):
    """Run one Redis command. On a Redis error, log it once and return None (read as a miss)."""
    try:
        return fn()
    except redis.RedisError as exc:
        _log_once(f"cache: Redis call failed ({type(exc).__name__}); answering without the cache")
        return None


class MemoryCache:
    """Keeps the last answer per key for `ttl` seconds. A loader that raises stores nothing.

    The lock is held while a loader runs, so concurrent callers wait for one fetch instead of
    starting several. A loader must not read the same cache, or it waits on its own lock."""

    def __init__(self, ttl: float):
        self.ttl = ttl
        self._items: dict = {}
        self._lock = threading.Lock()

    def get(self, key, loader):
        with self._lock:
            hit = self._items.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
            value = loader()
            self._items = {k: v for k, v in self._items.items() if time.time() - v[0] < self.ttl}
            self._items[key] = (time.time(), value)
            return value

    def peek(self, key):
        """The cached value if fresh, else None. Never runs a loader."""
        with self._lock:
            hit = self._items.get(key)
            return hit[1] if hit and time.time() - hit[0] < self.ttl else None

    def age(self, key) -> float | None:
        """Seconds since the value was stored, if it is still fresh; else None."""
        with self._lock:
            hit = self._items.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return time.time() - hit[0]
            return None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class RedisCache:
    """The same interface, kept in Redis. No lock here: Redis is shared by every process, and a
    loader that reads the same cache is safe. Two processes may both load a key at a cold start;
    that costs one extra upstream fetch, not a wrong answer."""

    def __init__(self, client: redis.Redis, namespace: str, ttl: float):
        self.client = client
        self.namespace = namespace
        self.ttl = max(1, int(ttl))

    def _name(self, key) -> str:
        return f"{_PREFIX}:{self.namespace}:{json.dumps(key, sort_keys=True)}"

    def get(self, key, loader):
        name = self._name(key)
        hit = _redis_call(lambda: self.client.get(name))
        if hit is not None:
            return json.loads(hit)["v"]
        value = loader()  # a loader error propagates, and nothing is stored for it
        payload = json.dumps({"v": value})  # raises TypeError for a value that is not JSON-friendly
        _redis_call(lambda: self.client.set(name, payload, ex=self.ttl))
        return value

    def peek(self, key):
        hit = _redis_call(lambda: self.client.get(self._name(key)))
        return json.loads(hit)["v"] if hit is not None else None

    def age(self, key) -> float | None:
        remaining = _redis_call(lambda: self.client.ttl(self._name(key)))
        if remaining is None or remaining < 0:  # missing (-2) or no expiry (-1)
            return None
        return float(self.ttl - remaining)

    def clear(self) -> None:
        names = (
            _redis_call(lambda: list(self.client.scan_iter(match=f"{_PREFIX}:{self.namespace}:*")))
            or []
        )
        for name in names:
            _redis_call(lambda n=name: self.client.delete(n))


_client: redis.Redis | None = None
_client_checked = False


def _redis_client() -> redis.Redis | None:
    """One shared client, or None when REDIS_URL is unset or Redis does not answer a ping."""
    global _client, _client_checked
    if _client_checked:
        return _client
    _client_checked = True
    url = os.environ.get("REDIS_URL", "").strip()
    if not url:
        return None
    candidate = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)
    try:
        candidate.ping()
    except redis.RedisError as exc:
        print(f"cache: Redis not reachable at startup, using memory caches: {exc}", file=sys.stderr)
        return None
    _client = candidate
    return _client


def make_cache(namespace: str, ttl: float):
    """A Redis cache when Redis is configured and reachable, otherwise a memory cache."""
    client = _redis_client()
    return RedisCache(client, namespace, ttl) if client is not None else MemoryCache(ttl)
