"""Front page numbers: computed once, reused for ten minutes, age stated."""

from __future__ import annotations

import pandas as pd
import pytest

from app.routers import overview as overview_router


@pytest.fixture(autouse=True)
def clear_cache():
    overview_router.CACHE.clear()
    yield
    overview_router.CACHE.clear()


def test_overview_reuses_the_answer_and_states_the_newest_file(client, fake):
    put, data = fake
    calls = {"pipeline": 0}

    def pipeline():
        calls["pipeline"] += 1
        feeds = pd.DataFrame(
            {
                "hours": [2.0, 900.0],
                "last_update": pd.to_datetime(
                    ["2026-12-28T06:00:00Z", "2026-11-20T06:00:00Z"], utc=True
                ),
            }
        )
        return {"status": "healthy"}, feeds

    put(data, "pipeline", pipeline)
    put(
        data,
        "brands_df",
        lambda: pd.DataFrame(
            {"last_update": pd.to_datetime(["2026-12-28T06:00:00Z"], utc=True)}
        ),
    )
    put(
        data,
        "stores_df",
        lambda: pd.DataFrame({"is_live": [True, True], "city": ["חיפה", ""]}),
    )
    first = client.get("/api/overview")
    second = client.get("/api/overview")
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert calls["pipeline"] == 1
    assert first.json()["newest_file"].startswith("2026-12-28T06:00:00")
    assert first.json()["stale_feeds"] == 1


def test_missing_asset_is_a_real_404_not_the_front_page(client):
    from app.main import WEB_DIST

    if not WEB_DIST.is_dir():
        pytest.skip("web dist is built on the serving machine, not in the repo")
    r = client.get("/assets/index-doesnotexist.js")
    assert r.status_code == 404
    assert "text/html" not in r.headers["content-type"]


def test_front_page_short_cache_and_hashed_assets_are_kept(client):
    from app.main import WEB_DIST

    if not WEB_DIST.is_dir():
        pytest.skip("web dist is built on the serving machine, not in the repo")
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["cache-control"] == (
        "public, max-age=120, stale-while-revalidate=600"
    )
    assert page.headers["etag"]
    again = client.get("/", headers={"If-None-Match": page.headers["etag"]})
    assert again.status_code == 304
    assert again.headers["cache-control"] == page.headers["cache-control"]
    api = client.get("/api/health")
    assert "stale-while-revalidate" not in api.headers.get("cache-control", "")
    asset = next((WEB_DIST / "assets").glob("*.js"), None)
    if asset is None:
        pytest.skip("no built asset to check")
    r = client.get(f"/assets/{asset.name}")
    assert r.status_code == 200
    assert "immutable" in r.headers["cache-control"]
