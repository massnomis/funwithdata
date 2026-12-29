"""Contract checks for the nadlan2 API: health shape, error shapes, cache
behaviour. No database or live service needed; Redis is fakeredis."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SERVICE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE))

from api.app import create_app  # noqa: E402
from api.cache import Cache  # noqa: E402
from api.config import load_settings  # noqa: E402

fakeredis = pytest.importorskip("fakeredis")


def fake_cache():
    c = Cache(None, 3600)
    c.client = fakeredis.FakeRedis(decode_responses=True)
    return c


def client(tmp_path, cache=None, **over):
    s = load_settings({"NADLAN_PRICES": str(tmp_path),
                       "NADLAN_DB": str(tmp_path / "missing.sqlite")})
    s = s.__class__(**{**s.__dict__, **over})
    return TestClient(create_app(s, cache if cache is not None else fake_cache()))


def test_health_shape_and_degraded_database(tmp_path):
    r = client(tmp_path).get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"ok", "database", "deals_through", "redis",
                         "redis_error", "cache_errors"}
    # Degraded, not down: ok stays true, database/deals_through say why.
    assert body["ok"] is True and body["database"] is False
    assert body["deals_through"] is None and body["redis"] is True
    assert body["cache_errors"] == 0


def test_error_shapes_are_detail_strings(tmp_path):
    c = client(tmp_path)
    r = c.get("/v1/comps", params={"code": 3000, "area": 80})
    assert r.status_code == 503 and isinstance(r.json()["detail"], str)
    r = c.get("/v1/saved/short")
    assert r.status_code == 404 and isinstance(r.json()["detail"], str)
    r = c.get("/v1/nope")
    assert r.status_code == 404 and isinstance(r.json()["detail"], str)


def test_validation_errors_are_422_with_detail_list(tmp_path):
    c = client(tmp_path)
    for url, params in [
        ("/v1/search", {"q": "x"}),                       # too short
        ("/v1/search/addresses", {"code": 3000, "q": "ab"}),
        ("/v1/comps", {"code": 3000, "area": 5}),         # area below floor
        ("/v1/comps", {"code": 3000, "area": 80, "window": 7}),
        ("/v1/parcels/3000/abc/1", None),
    ]:
        r = c.get(url, params=params)
        assert r.status_code == 422, (url, r.text)
        assert "detail" in r.json()
    r = c.post("/v1/saved", json={"code": 3000, "area": 80, "rooms": 30})
    assert r.status_code == 422 and "detail" in r.json()


def test_rate_limit_shape_and_retry_after(tmp_path):
    c = client(tmp_path, rate_limit=2, rate_window=60)
    assert [c.get("/v1/search", params={"q": "zz"}).status_code
            for _ in range(2)] == [503, 503]  # no database, but counted
    r = c.get("/v1/search", params={"q": "zz"})
    assert r.status_code == 429
    assert r.headers["Retry-After"] == "60"
    assert isinstance(r.json()["detail"], str)
    assert c.get("/v1/health").status_code == 200  # health exempt


def test_cache_without_redis_is_a_no_op():
    c = Cache(None, 3600)
    assert c.up is False
    assert c.get_json("api:x") is None
    c.set_json("api:x", {"a": 1})  # must not raise
    assert c.over_limit("who", 1, 60) is False
    assert c.errors == 0


def test_cache_round_trip_and_corrupt_entry_counts_as_error():
    c = fake_cache()
    c.set_json("api:x", {"a": 1})
    assert c.get_json("api:x") == {"a": 1}
    assert 0 < c.client.ttl("api:x") <= 3600
    c.client.set("api:bad", "not json")
    assert c.get_json("api:bad") is None  # served without cache, not a 500
    assert c.errors == 1
