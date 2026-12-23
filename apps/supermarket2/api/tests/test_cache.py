"""The basket cache (time limit, size limit, key order) and response compression."""

from __future__ import annotations

from starlette.middleware.gzip import GZipMiddleware

from app.cache import MISS, TTLCache, key_for
from app.main import app
from app.routers import basket as basket_router


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_entries_expire_after_their_time_limit():
    clock = Clock()
    c = TTLCache(maxsize=10, ttl=60, clock=clock)
    c.set("a", 1)
    clock.now = 59
    assert c.get("a") == 1
    clock.now = 61
    assert c.get("a") is MISS
    assert len(c) == 0


def test_oldest_entry_is_dropped_past_the_size_limit():
    c = TTLCache(maxsize=2, ttl=600)
    c.set("a", 1)
    c.set("b", 2)
    c.get("a")  # a is now the most recently used
    c.set("c", 3)
    assert c.get("b") is MISS
    assert c.get("a") == 1 and c.get("c") == 3


def test_key_does_not_depend_on_key_order():
    assert key_for({"x": 1, "y": [1, 2]}) == key_for({"y": [1, 2], "x": 1})
    assert key_for({"x": 1}) != key_for({"x": 2})


def test_repeated_basket_is_priced_once(client, monkeypatch):
    calls = []

    def fake_price(req):
        calls.append(1)
        return {"stores": [], "n": len(calls)}

    monkeypatch.setattr(basket_router, "_price_basket", fake_price)
    basket_router.CACHE.clear()
    body = {"items": [{"kind": "produce", "label": "Mango", "qty": 1, "key": "mango"}]}
    first = client.post("/api/basket", json=body).json()
    second = client.post("/api/basket", json=body).json()
    assert first == second
    assert len(calls) == 1
    basket_router.CACHE.clear()


def test_gzip_compression_is_enabled_for_the_app():
    assert any(m.cls is GZipMiddleware for m in app.user_middleware)
