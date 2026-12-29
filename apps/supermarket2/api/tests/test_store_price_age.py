"""The store-price answer dates its price on both paths: the collected
cross-chain answer by its source fetch time, the catalogue fallback by
the catalogue build time. An unknown time stays null, never "now"."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from app import bridge

FETCHED = datetime(2026, 12, 20, 8, 30, tzinfo=UTC).timestamp()
BARCODE = "7290004131074"

CATALOGUE = pd.DataFrame(
    [
        {
            "barcode": 7290004131074,
            "name": "milk",
            "term": "milk",
            "category": "dairy",
            "stores": 2,
            "banners": 2,
            "typical": 7.35,
            "min": 5.9,
            "max": 7.35,
            "cheapest_banner": "A",
            "cheapest_store": "S1",
            "cheapest_city": "X",
        }
    ]
)

ROWS = pd.DataFrame(
    [
        {"barcode": 7290004131074, "store_id": "s1", "chain_id": "c1", "price": 5.9},
        {"barcode": 7290004131074, "store_id": "s2", "chain_id": "c2", "price": 7.35},
    ]
)


@pytest.fixture
def catalogue(monkeypatch):
    monkeypatch.setattr(bridge.catalog, "products", lambda: CATALOGUE, raising=False)
    monkeypatch.setattr(bridge.catalog, "built_age", lambda: 2.0, raising=False)
    monkeypatch.setattr(
        bridge.catalog, "store_price_rows", lambda bc: ROWS, raising=False
    )
    return bridge.catalog


def _not_collected(fake):
    setattr_, mod = fake
    from osm_client import OSMNotFound  # the stub's class

    def boom(*args):
        raise OSMNotFound("Not collected yet")

    setattr_(mod, "product_prices", boom)


def test_catalogue_fallback_store_price_is_dated_by_catalogue_build(
    client, fake, catalogue
):
    _not_collected(fake)
    body = client.get("/api/stores/s1/price", params={"barcode": BARCODE}).json()
    assert body["found"] is True and body["source"] == "catalogue"
    prices_at = datetime.fromisoformat(body["prices_as_of"]).timestamp()
    assert abs((datetime.now(UTC).timestamp() - 2 * 3600) - prices_at) < 120


def test_catalogue_fallback_unknown_build_time_is_null_not_now(
    client, fake, catalogue, monkeypatch
):
    _not_collected(fake)
    monkeypatch.setattr(bridge.catalog, "built_age", lambda: None, raising=False)
    body = client.get("/api/stores/s1/price", params={"barcode": BARCODE}).json()
    assert body["found"] is True
    assert body["prices_as_of"] is None


def test_collected_store_price_is_dated_by_source_fetch(client, fake):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "s1",
                "banner": "A",
                "brand": "A",
                "store_name": "S1",
                "city_en": "X",
                "city_key": "x",
                "price": 5.9,
            },
            {
                "store_id": "s2",
                "banner": "B",
                "brand": "B",
                "store_name": "S2",
                "city_en": "X",
                "city_key": "x",
                "price": 7.35,
            },
        ]
    )
    pp = SimpleNamespace(
        barcode=1, name="milk", manufacturer="", stores=stores, typical=7.35, empty=False
    )
    setattr_(mod, "product_prices", lambda bc: pp)
    seen = []
    setattr_(mod, "source_fetched_at", lambda name: seen.append(name) or FETCHED)
    body = client.get("/api/stores/s1/price", params={"barcode": BARCODE}).json()
    assert body["found"] is True and body["price"] == 5.9
    assert body["prices_as_of"] == "2026-12-20T08:30:00+00:00"
    assert seen == [f"xchain_{BARCODE}.json"]
