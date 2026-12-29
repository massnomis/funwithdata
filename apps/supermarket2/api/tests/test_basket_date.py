"""Basket totals are dated by every price behind them, produce included.

A produce-only basket used to answer prices_as_of=null ("We don't know
when these prices were collected") even though every produce row carries
its own lastUpdated time: the date only ever came from product barcodes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from app.routers import basket as basket_router


def _setup(client, fake, monkeypatch, *, produce_rows, fetched_at=None):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "1", "store_name": "S1", "banner": "A", "brand": "A",
                "city": "x", "area_id": "r1", "address": "", "total": 5.0,
                "carried": 1, "missing": "", "filled": 0.0, "est_total": 5.0,
            }
        ]
    )
    items = pd.DataFrame(
        [{"id": 0, "label": "Potatoes", "qty": 1, "unit": "kg", "typical": 5.5,
          "line_typical": 5.5, "options": 1, "cheapest_banner": "A",
          "cheapest_price": 5.0, "stores": 1}]
    )
    res = SimpleNamespace(items=items, stores=stores, typical_total=5.5, n_items=1)
    setattr_(mod, "many_product_prices", lambda bcs: {bc: object() for bc in bcs})
    setattr_(mod, "compute_basket", lambda payload, prices, produce: res)
    setattr_(mod, "best_store_pairs", lambda r, ranked: pd.DataFrame())
    setattr_(
        mod,
        "stores_df",
        lambda: pd.DataFrame(
            [{"store_id": "1", "lat": 32.0, "lon": 34.8, "dot_lat": 32.0,
              "dot_lon": 34.8, "area_id": "r1", "city_en": "X"}]
        ),
    )
    setattr_(mod, "source_fetched_at", lambda name: fetched_at)
    from app.bridge import produce as produce_bridge

    frame = pd.DataFrame(produce_rows)
    monkeypatch.setattr(produce_bridge, "standard", lambda: frame, raising=False)
    monkeypatch.setattr(produce_bridge, "main_basis", lambda x: x, raising=False)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    return client


def test_produce_only_basket_is_dated_by_oldest_produce_update(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[
            {"key": "potato", "updated": pd.Timestamp("2026-12-28T06:00:00Z")},
            {"key": "potato", "updated": pd.Timestamp("2026-12-29T06:00:00Z")},
            {"key": "tomato", "updated": pd.Timestamp("2026-12-27T06:00:00Z")},
        ],
    )
    body = {"items": [
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
        {"kind": "produce", "label": "Tomatoes", "qty": 1, "key": "tomato"},
    ]}
    answer = client.post("/api/basket", json=body).json()
    assert answer["prices_as_of"] == "2026-12-27T06:00:00+00:00"
    assert answer["undated_barcodes"] == 0
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()


def test_mixed_basket_takes_the_oldest_of_product_and_produce(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[{"key": "potato", "updated": "2026-12-29T06:00:00Z"}],
        fetched_at=pd.Timestamp("2026-12-26T06:00:00Z").timestamp(),
    )
    body = {"items": [
        {"kind": "product", "label": "Milk", "qty": 1, "barcodes": [7290004131074]},
        {"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"},
        {"kind": "produce", "label": "Mango", "qty": 1, "key": "mango"},
    ]}
    answer = client.post("/api/basket", json=body).json()
    assert answer["prices_as_of"] == "2026-12-26T06:00:00+00:00"
    # The mango has no produce row at all: counted undated, never dated by the rest.
    assert answer["undated_barcodes"] == 1
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()


def test_produce_with_no_update_time_stays_unknown(client, fake, monkeypatch):
    _setup(
        client, fake, monkeypatch,
        produce_rows=[{"key": "potato", "updated": pd.NaT}],
    )
    body = {"items": [{"kind": "produce", "label": "Potatoes", "qty": 1, "key": "potato"}]}
    answer = client.post("/api/basket", json=body).json()
    assert answer["prices_as_of"] is None
    assert answer["undated_barcodes"] == 1
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
