"""Price pages date their prices by the source fetch time, and an uncollected search
explains itself instead of dead-ending."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd

FETCHED = datetime(2026, 12, 20, 8, 30, tzinfo=UTC).timestamp()


def test_search_reports_when_its_prices_were_collected(client, fake):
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
    assert body["prices_as_of"] == "2026-12-20T08:30:00+00:00"
    assert seen == [mod.search_cache_name("חלב")]  # English is searched under its Hebrew name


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
