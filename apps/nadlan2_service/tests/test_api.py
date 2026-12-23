"""Tests for the nadlan2 API. Run from apps/nadlan2_service/:  python -m pytest -q tests

Database checks need the deal database (NADLAN_DB, or the pipeline's default path) and skip
without it. Redis is replaced by fakeredis here; a real server can be tried by setting
NADLAN_REDIS_URL and running the Redis integration test with it.
"""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parent
sys.path.insert(0, str(SERVICE))

from api.app import create_app, window_since  # noqa: E402
from api.cache import Cache  # noqa: E402
from api.config import load_settings  # noqa: E402

fakeredis = pytest.importorskip("fakeredis")

PRICES = Path(__import__("os").environ.get("NADLAN_PRICES", REPO / "nadlan_prices"))
DB = Path(__import__("os").environ.get("NADLAN_DB", PRICES / "data" / "nadlan.sqlite"))
SITE_DATA = REPO / "nadlan2" / "data"
needs_db = pytest.mark.skipif(not DB.exists(), reason="deal database not present; set NADLAN_DB")


def settings(**over):
    env = {"NADLAN_PRICES": str(PRICES), "NADLAN_DB": str(DB)}
    s = load_settings(env)
    return s.__class__(**{**s.__dict__, **over})


def fake_cache(rate_limit_off=True):
    c = Cache(None, 3600)
    c.client = fakeredis.FakeRedis(decode_responses=True)
    return c


def client(cache=None, **over):
    s = settings(**over)
    return TestClient(create_app(s, cache if cache is not None else fake_cache()))


# ----- pure helpers -----


def test_window_keeps_day_and_clamps_to_month_end():
    assert window_since("2026-09-17", 12) == "2025-09-17"
    assert window_since("2026-03-31", 1) == "2026-02-28"
    assert window_since("2024-03-31", 1) == "2024-02-29"
    assert window_since("2026-01-15", 3) == "2025-10-15"
    assert window_since("2026-09-17", 3) == "2026-06-17"


def test_settings_read_environment_and_default_safely():
    s = load_settings({})
    assert s.redis_url is None and s.rate_limit == 60 and s.trust_proxy is False
    s = load_settings(
        {
            "NADLAN_REDIS_URL": "redis://x/0",
            "NADLAN_CORS_ORIGINS": "https://a.example, https://b.example",
        }
    )
    assert s.redis_url == "redis://x/0"
    assert s.cors_origins == ("https://a.example", "https://b.example")


# ----- service without a database -----


def test_health_reports_missing_database_without_failing(tmp_path):
    s = settings(db_path=tmp_path / "missing.sqlite")
    c = TestClient(create_app(s, fake_cache()))
    body = c.get("/v1/health").json()
    assert body["ok"] is True and body["database"] is False and body["redis"] is True


def test_sales_endpoints_refuse_when_database_is_missing(tmp_path):
    s = settings(db_path=tmp_path / "missing.sqlite")
    c = TestClient(create_app(s, fake_cache()))
    assert c.get("/v1/parcels/3000/6441/1").status_code == 503
    assert c.get("/v1/comps", params={"code": 3000, "area": 80}).status_code == 503


def test_parcel_numbers_are_validated():
    c = client(fake_cache())
    assert c.get("/v1/parcels/3000/abc/1").status_code == 422
    assert c.get("/v1/parcels/3000/6441/1; drop").status_code in (404, 422)


def test_comps_window_must_be_allowed():
    c = client()
    assert c.get("/v1/comps", params={"code": 3000, "area": 80, "window": 7}).status_code == 422


def test_saved_search_needs_redis():
    c = client(cache=Cache(None, 3600))  # no Redis client at all
    r = c.post("/v1/saved", json={"code": 3000, "area": 80})
    assert r.status_code == 503


def test_saved_token_format_is_checked():
    c = client()
    assert c.get("/v1/saved/short").status_code == 404
    assert c.get("/v1/saved/" + "a" * 20 + "%2F..").status_code == 404


# ----- real data -----


@needs_db
def test_parcel_counts_match_the_site_files():
    body = json.loads((SITE_DATA / "parcels" / "3000.json").read_text(encoding="utf-8"))
    c = client()
    checked = 0
    for key, info in list(body["parcels"].items())[:5]:
        gush, helka = key.split("-")
        r = c.get(f"/v1/parcels/3000/{gush}/{helka}", params={"limit": 200})
        assert r.status_code == 200, r.text
        assert r.json()["count"] == info["n"], key
        checked += 1
    assert checked == 5


@needs_db
def test_parcel_sales_are_newest_first_and_whole_units():
    body = json.loads((SITE_DATA / "parcels" / "3000.json").read_text(encoding="utf-8"))
    key, info = max(body["parcels"].items(), key=lambda kv: kv[1]["n"])
    gush, helka = key.split("-")
    body = client().get(f"/v1/parcels/3000/{gush}/{helka}").json()
    dates = [s["date"] for s in body["sales"]]
    assert dates == sorted(dates, reverse=True)
    assert body["count"] == info["n"]
    assert body["shown"] == min(info["n"], 200)


@needs_db
def test_comps_match_the_comps_file_by_brute_force():
    rows = json.loads((SITE_DATA / "comps" / "3000.json").read_text(encoding="utf-8"))["rows"]
    c = client()
    res = c.get("/v1/comps", params={"code": 3000, "area": 80, "window": 12, "limit": 200}).json()
    lo, hi = 80 * 0.85, 80 * 1.15
    expect = [r for r in rows if r[0] >= res["since"] and lo <= r[2] <= hi]
    assert res["total"] == len(expect)
    assert res["area_range"] == [round(lo, 1), round(hi, 1)]
    assert [r["date"] for r in res["rows"]] == [
        r[0] for r in sorted(expect, key=lambda r: r[0], reverse=True)
    ][:200]


@needs_db
def test_comps_rooms_and_build_filters_narrow_the_result():
    c = client()
    base = c.get("/v1/comps", params={"code": 3000, "area": 80, "window": 12}).json()["total"]
    rooms = c.get("/v1/comps", params={"code": 3000, "area": 80, "window": 12, "rooms": 3}).json()[
        "total"
    ]
    built = c.get(
        "/v1/comps", params={"code": 3000, "area": 80, "window": 12, "built": 1995}
    ).json()["total"]
    assert rooms <= base and built <= base
    assert rooms > 0


@needs_db
def test_search_finds_towns_before_neighbourhoods():
    res = client().get("/v1/search", params={"q": "ירושלים"}).json()["results"]
    assert res and res[0]["kind"] == "settlement"


@needs_db
def test_address_search_needs_three_characters():
    c = client()
    assert c.get("/v1/search/addresses", params={"code": 3000, "q": "ab"}).status_code == 422


@needs_db
def test_cached_responses_are_reused():
    cache = fake_cache()
    c = client(cache=cache)
    first = c.get("/v1/parcels/3000/6441/1").json()
    keys = [k for k in cache.client.keys("api:*")]
    assert keys, "response was not cached"
    cache.client.set(keys[0], json.dumps({"cached": True}))
    again = c.get("/v1/parcels/3000/6441/1").json()
    assert again == {"cached": True} and first != again


def test_rate_limit_returns_429_after_the_allowance():
    cache = fake_cache()
    c = client(cache=cache, rate_limit=3, rate_window=60)
    codes = [c.get("/v1/search", params={"q": "zz"}).status_code for _ in range(4)]
    assert codes[:3] == [200, 200, 200] or codes[:3] == [503, 503, 503]
    assert codes[3] == 429


def test_health_is_exempt_from_rate_limit():
    c = client(cache=fake_cache(), rate_limit=1, rate_window=60)
    assert all(c.get("/v1/health").status_code == 200 for _ in range(3))


@needs_db
def test_saved_search_reports_new_sales_once():
    cache = fake_cache()
    c = client(cache=cache)
    saved = c.post("/v1/saved", json={"code": 3000, "area": 80, "window": 12})
    assert saved.status_code == 201, saved.text
    token = saved.json()["token"]
    assert len(token) >= 16

    detail = c.get(f"/v1/saved/{token}").json()
    assert detail["search"]["code"] == 3000 and detail["total"] > 0

    first = c.get(f"/v1/saved/{token}/changes").json()
    assert first["new_sales"] == 0  # nothing newer than the check date at creation

    # Move the check date back, so the sales of the last weeks count as new.
    rec = cache.get_saved(token)
    rec["last_checked"] = window_since(rec["last_checked"], 2)
    cache.update_saved(token, rec)
    second = c.get(f"/v1/saved/{token}/changes").json()
    assert second["new_sales"] > 0
    third = c.get(f"/v1/saved/{token}/changes").json()
    assert third["new_sales"] == 0


def test_saved_search_validates_its_input():
    c = client(cache=fake_cache())
    assert c.post("/v1/saved", json={"code": 3000, "area": 5}).status_code == 422
    assert c.post("/v1/saved", json={"code": 3000, "area": 80, "rooms": 30}).status_code == 422


@pytest.mark.skipif(
    not __import__("os").environ.get("NADLAN_REDIS_URL"),
    reason="set NADLAN_REDIS_URL to test a real Redis",
)
def test_real_redis_round_trip():
    import os

    cache = Cache(os.environ["NADLAN_REDIS_URL"], 60)
    assert cache.up
    cache.set_json("api:test", {"a": 1}, ttl=30)
    assert cache.get_json("api:test") == {"a": 1}
    assert cache.over_limit("tester", 2, 60) is False
