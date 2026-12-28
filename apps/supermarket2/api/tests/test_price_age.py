"""Price pages date their prices by the source fetch time, and an uncollected search
explains itself instead of dead-ending."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd

FETCHED = datetime(2026, 12, 20, 8, 30, tzinfo=UTC).timestamp()


def test_search_dates_the_list_not_prices_it_does_not_show(client, fake):
    setattr_, mod = fake
    setattr_(
        mod,
        "search_products",
        lambda q: pd.DataFrame(
            [{"barcode": 7290000066318, "name": "x", "manufacturer": "", "feeds": 1, "score": 1}]
        ),
    )
    seen = []
    setattr_(mod, "source_fetched_at", lambda name: seen.append(name) or FETCHED)
    body = client.get("/api/search", params={"q": "milk"}).json()
    # The search answer is a product list with no prices in it, so its
    # collection time is results_as_of and prices_as_of stays unknown
    # rather than dressing the list time up as a price time.
    assert body["results_as_of"] == "2026-12-20T08:30:00+00:00"
    assert body["prices_as_of"] is None
    assert seen == [mod.search_cache_name("חלב")]  # English is searched under its Hebrew name


def test_search_typical_prices_are_dated_by_the_catalogue_build(client, fake, monkeypatch):
    """Typical/min copied into search rows come from the catalogue, so
    prices_as_of is the catalogue build time, not the list time."""
    setattr_, mod = fake
    setattr_(
        mod,
        "search_products",
        lambda q: pd.DataFrame(
            [{"barcode": 7290000066318, "name": "x", "manufacturer": "", "feeds": 1, "score": 1}]
        ),
    )
    setattr_(mod, "source_fetched_at", lambda name: FETCHED)
    from app.routers import products as products_router

    catalogue = pd.DataFrame(
        [
            {
                "barcode": 7290000066318,
                "name": "x",
                "term": "חלב",
                "category": "dairy",
                "stores": 10,
                "banners": 2,
                "typical": 7.35,
                "min": 5.9,
                "max": 8.5,
                "cheapest_banner": "A",
                "cheapest_store": "S1",
                "cheapest_city": "X",
            }
        ]
    )
    monkeypatch.setattr(
        products_router.bridge,
        "catalog",
        SimpleNamespace(products=lambda: catalogue, built_age=lambda: 2.0),
        raising=False,
    )
    body = client.get("/api/search", params={"q": "milk"}).json()
    assert body["results"][0]["typical"] == 7.35
    assert body["results_as_of"] == "2026-12-20T08:30:00+00:00"
    prices_at = datetime.fromisoformat(body["prices_as_of"]).timestamp()
    assert abs((datetime.now(UTC).timestamp() - 2 * 3600) - prices_at) < 120


def test_product_reports_when_its_prices_were_collected(client, fake):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "1",
                "banner": "A",
                "brand": "A",
                "store_name": "S1",
                "city_en": "X",
                "city_key": "x",
                "price": 4.0,
            }
        ]
    )
    pp = SimpleNamespace(
        barcode=1, name="x", manufacturer="", stores=stores, typical=4.0, empty=False
    )
    setattr_(mod, "product_prices", lambda bc: pp)
    setattr_(mod, "banner_summary", lambda df, typical: pd.DataFrame(columns=["banner"]))
    seen = []
    setattr_(mod, "source_fetched_at", lambda name: seen.append(name) or FETCHED)
    body = client.get("/api/products/7290000066318").json()
    assert body["prices_as_of"] == "2026-12-20T08:30:00+00:00"
    assert seen == ["xchain_7290000066318.json"]


def test_unknown_fetch_time_is_reported_as_unknown_not_now(client, fake):
    setattr_, mod = fake
    setattr_(
        mod,
        "search_products",
        lambda q: pd.DataFrame(columns=["barcode", "name", "manufacturer", "feeds"]),
    )
    setattr_(mod, "source_fetched_at", lambda name: None)
    body = client.get("/api/search", params={"q": "milk"}).json()
    assert body["results_as_of"] is None
    assert body["prices_as_of"] is None


def test_uncollected_search_says_who_collects_and_what_happens_next(client, fake):
    setattr_, mod = fake
    from osm_client import OSMNotFound  # the stub's class

    def missing(q):
        raise OSMNotFound(
            "Not collected yet: nobody has collected prices for 'milk' yet, so Basket Map "
            "has nothing saved to show."
        )

    setattr_(mod, "search_products", missing)
    r = client.get("/api/search", params={"q": "milk"})
    # Uncollected is queued for collection, not a dead-end 404.
    assert r.status_code == 202
    assert r.json()["state"] == "collecting"
