"""Caches for upstream answers: Redis when REDIS_URL is set, otherwise memory in this process.

Redis: each value is stored as JSON under busmap:<namespace>:<key>, with the TTL as its expiry.
So every cached value must be JSON-friendly (dicts, lists, strings, numbers, booleans, None).

Memory: the same interface inside one process. Used when REDIS_URL is not set, and in tests.

A Redis error never breaks a request. The cache logs it once and loads the answer as if nothing
were cached. If Redis is unreachable when the server starts, memory is used for that run.

Stale-while-revalidate: a cache may keep an expired value for `stale_grace` extra seconds.
`peek` only ever returns a fresh value and never waits for a loader; `peek_stale` returns the
last value with its age, fresh or not, so a caller can serve it at once and refresh behind it.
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

    One loader per key runs at a time (single-flight): concurrent callers for the same key
    wait for that one fetch instead of starting several. The lock itself is only held for
    the bookkeeping, never while a loader runs, so `peek`/`peek_stale`/`age` answer at once
    even mid-fetch — that is what lets a request serve the stale value instead of queueing
    behind a slow upstream. A loader must not `get` its own key, or it waits on itself."""

    def __init__(self, ttl: float, stale_grace: float = 0):
        self.ttl = ttl
        self.stale_grace = stale_grace
        self._items: dict = {}
        self._loading: dict = {}
        self._lock = threading.Lock()

    def get(self, key, loader):
        while True:
            with self._lock:
                hit = self._items.get(key)
                if hit and time.time() - hit[0] < self.ttl:
                    return hit[1]
                event = self._loading.get(key)
                if event is None:
                    event = threading.Event()
                    self._loading[key] = event
                    break  # this caller runs the loader
            event.wait()  # another caller is loading this key; then re-check
        try:
            value = loader()
        except BaseException:
            with self._lock:
                self._loading.pop(key, None)
            event.set()  # waiters wake and one of them retries as the loader
            raise
        with self._lock:
            now = time.time()
            keep = self.ttl + self.stale_grace
            self._items = {k: v for k, v in self._items.items() if now - v[0] < keep}
            self._items[key] = (now, value)
            self._loading.pop(key, None)
        event.set()
        return value

    def peek(self, key):
        """The cached value if fresh, else None. Never runs or waits for a loader."""
        with self._lock:
            hit = self._items.get(key)
            return hit[1] if hit and time.time() - hit[0] < self.ttl else None

    def peek_stale(self, key) -> tuple | None:
        """(value, age_seconds) for the last stored value, fresh or expired within the
        stale grace; else None. Never runs or waits for a loader."""
        with self._lock:
            hit = self._items.get(key)
            if not hit:
                return None
            age = time.time() - hit[0]
            return (hit[1], age) if age < self.ttl + self.stale_grace else None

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
    that costs one extra upstream fetch, not a wrong answer.

    The stored envelope carries the store time, so freshness is judged from it and an expired
    value can still be peeked (stale-while-revalidate) until ttl + stale_grace, when Redis
    drops the key. Entries written before the envelope had a store time count as fresh until
    they expire, exactly as they did when written."""

    def __init__(self, client: redis.Redis, namespace: str, ttl: float, stale_grace: float = 0):
        self.client = client
        self.namespace = namespace
        self.ttl = max(1, int(ttl))
        self.stale_grace = max(0, int(stale_grace))

    def _name(self, key) -> str:
        return f"{_PREFIX}:{self.namespace}:{json.dumps(key, sort_keys=True)}"

    def _entry(self, key) -> tuple | None:
        """(value, age_seconds or None when unknown) for the stored entry, else None."""
        hit = _redis_call(lambda: self.client.get(self._name(key)))
        if hit is None:
            return None
        envelope = json.loads(hit)
        stored = envelope.get("at")
        age = time.time() - stored if isinstance(stored, (int, float)) else None
        return envelope["v"], age

    def get(self, key, loader):
        entry = self._entry(key)
        if entry is not None and (entry[1] is None or entry[1] < self.ttl):
            return entry[0]
        value = loader()  # a loader error propagates, and nothing is stored for it
        # raises TypeError for a value that is not JSON-friendly
        payload = json.dumps({"v": value, "at": time.time()})
        _redis_call(
            lambda: self.client.set(self._name(key), payload, ex=self.ttl + self.stale_grace)
        )
        return value

    def peek(self, key):
        entry = self._entry(key)
        if entry is None or (entry[1] is not None and entry[1] >= self.ttl):
            return None
        return entry[0]

    def peek_stale(self, key) -> tuple | None:
        entry = self._entry(key)
        if entry is None:
            return None
        value, age = entry
        if age is None:  # legacy entry: its remaining life is all we know
            remaining = _redis_call(lambda: self.client.ttl(self._name(key)))
            age = float(self.ttl - remaining) if remaining is not None and remaining >= 0 else 0.0
        return (value, age) if age < self.ttl + self.stale_grace else None

    def age(self, key) -> float | None:
        entry = self._entry(key)
        if entry is None:
            return None
        if entry[1] is not None:
            return entry[1] if entry[1] < self.ttl else None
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


def make_cache(namespace: str, ttl: float, stale_grace: float = 0):
    """A Redis cache when Redis is configured and reachable, otherwise a memory cache."""
    client = _redis_client()
    if client is not None:
        return RedisCache(client, namespace, ttl, stale_grace)
    return MemoryCache(ttl, stale_grace)
