"""Redis for the API: a response cache, per-client rate limiting and saved searches.

Redis is optional. Without ``NADLAN_REDIS_URL`` the API runs with no cache and no rate
limit, and saved searches are refused with 503. If Redis stops during a request, that
request is served without it (the cache is skipped, the rate limit lets the request
through), and the error is counted in ``errors`` for the health check.
"""

from __future__ import annotations

import json
import time

try:
    import redis
    from redis.exceptions import RedisError
except ImportError:  # the API still runs without the redis package installed
    redis = None

    class RedisError(Exception):
        pass


class Cache:
    def __init__(self, url: str | None, ttl: int) -> None:
        self.ttl = ttl
        self.errors = 0
        self.client = None
        self.error_text = None
        if url and redis is not None:
            try:
                self.client = redis.Redis.from_url(
                    url, socket_timeout=0.5, socket_connect_timeout=0.5, decode_responses=True
                )
                self.client.ping()
            except RedisError as err:
                self.error_text = str(err)
                self.client = None
        elif url:
            self.error_text = "the redis package is not installed"

    @property
    def up(self) -> bool:
        if self.client is None:
            return False
        try:
            self.client.ping()
            return True
        except RedisError:
            return False

    def _fail(self) -> None:
        self.errors += 1

    def get_json(self, key: str):
        if self.client is None:
            return None
        try:
            raw = self.client.get(key)
            return None if raw is None else json.loads(raw)
        except (RedisError, ValueError):
            self._fail()
            return None

    def set_json(self, key: str, value, ttl: int | None = None) -> None:
        if self.client is None:
            return
        try:
            self.client.set(key, json.dumps(value, ensure_ascii=False), ex=ttl or self.ttl)
        except RedisError:
            self._fail()

    def over_limit(self, who: str, limit: int, window: int) -> bool:
        """Fixed-window counter: True when ``who`` has used up ``limit`` requests this window."""
        if not limit or self.client is None:
            return False
        key = f"rl:{who}:{int(time.time() // window)}"
        try:
            n = self.client.incr(key)
            if n == 1:
                self.client.expire(key, window)
            return n > limit
        except RedisError:
            self._fail()
            return False

    # Saved searches: a random token names a JSON record that expires after ``days``.
    def put_saved(self, token: str, record: dict, ttl_seconds: int) -> bool:
        if self.client is None:
            return False
        try:
            self.client.set(
                f"saved:{token}", json.dumps(record, ensure_ascii=False), ex=ttl_seconds
            )
            return True
        except RedisError:
            self._fail()
            return False

    def get_saved(self, token: str) -> dict | None:
        if self.client is None:
            return None
        try:
            raw = self.client.get(f"saved:{token}")
            return None if raw is None else json.loads(raw)
        except (RedisError, ValueError):
            self._fail()
            return None

    def update_saved(self, token: str, record: dict) -> bool:
        """Rewrite a saved record, keeping its remaining lifetime."""
        if self.client is None:
            return False
        try:
            left = self.client.ttl(f"saved:{token}")
            if left is None or left < 0:
                return False
            self.client.set(f"saved:{token}", json.dumps(record, ensure_ascii=False), ex=left)
            return True
        except RedisError:
            self._fail()
            return False
