"""English search words, missing neighbourhood outlines, and basket reuse
across town picks (the map tap must not reprice every store)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from app.routers import basket as basket_router


def test_english_search_is_looked_up_in_hebrew(client, fake):
    setattr_, mod = fake
    seen = []

    def search_products(q):
        seen.append(q)
        return pd.DataFrame(
            [{"barcode": 7290004131074, "name": "חלב", "manufacturer": "", "feeds": 1}]
        )

    setattr_(mod, "search_products", search_products)
    body = client.get("/api/search", params={"q": "Milk"}).json()
    assert seen == ["חלב"]
    assert body["query"] == "Milk" and body["searched_as"] == "חלב"
    assert body["results"][0]["barcode"] == "7290004131074"


def test_hebrew_search_is_searched_as_typed(client, fake):
    setattr_, mod = fake
    seen = []
    setattr_(
        mod,
        "search_products",
        lambda q: seen.append(q) or pd.DataFrame(columns=["barcode", "name", "manufacturer", "feeds"]),
    )
    body = client.get("/api/search", params={"q": "במבה"}).json()
    assert seen == ["במבה"] and body["searched_as"] == "במבה"


def test_missing_hood_outlines_are_empty_not_an_error(client, monkeypatch):
    from app.routers import maps as maps_router

    monkeypatch.setattr(maps_router.hoods, "hood_outlines", lambda: None)
    r = client.get("/api/geo/hoods")
    assert r.status_code == 200
    assert r.json() == {"type": "FeatureCollection", "features": [], "available": False}


def test_town_pick_reuses_the_priced_basket(client, fake, monkeypatch):
    """Pricing happens once per list; switching town only re-slices it, and the
    answer says how many stores were compared and how old its prices are."""
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "1", "store_name": "S1", "banner": "A", "brand": "A",
                "city": "x", "area_id": "r1", "address": "הרצל 5", "total": 5.0,
                "carried": 1, "missing": "", "filled": 0.0, "est_total": 5.0,
            },
            {
                "store_id": "2", "store_name": "S2", "banner": "B", "brand": "B",
                "city": "y", "area_id": "r2", "address": "", "total": 6.0,
                "carried": 1, "missing": "", "filled": 0.0, "est_total": 6.0,
            },
        ]
    )
    items = pd.DataFrame(
        [{"id": 0, "label": "Milk", "qty": 1, "unit": "×", "typical": 5.5,
          "line_typical": 5.5, "options": 1, "cheapest_banner": "A",
          "cheapest_price": 5.0, "stores": 2}]
    )
    res = SimpleNamespace(items=items, stores=stores, typical_total=5.5, n_items=1)
    calls = []
    setattr_(mod, "many_product_prices", lambda bcs: calls.append(bcs) or {7290004131074: object()})
    setattr_(mod, "compute_basket", lambda payload, prices, produce: res)
    setattr_(mod, "best_store_pairs", lambda r, ranked: pd.DataFrame())
    setattr_(
        mod,
        "stores_df",
        lambda: pd.DataFrame(
            [
                {"store_id": "1", "lat": 32.0, "lon": 34.8, "dot_lat": 32.0,
                 "dot_lon": 34.8, "area_id": "r1", "city_en": "X"},
                {"store_id": "2", "lat": 31.0, "lon": 34.9, "dot_lat": 31.0,
                 "dot_lon": 34.9, "area_id": "r2", "city_en": "Y"},
            ]
        ),
    )
    setattr_(mod, "source_fetched_at", lambda name: 1_767_000_000.0)
    from app.bridge import produce as produce_bridge

    monkeypatch.setattr(produce_bridge, "standard", lambda: None, raising=False)
    monkeypatch.setattr(produce_bridge, "main_basis", lambda x: None, raising=False)
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
    body = {"items": [{"kind": "product", "label": "Milk", "qty": 1,
                       "barcodes": [7290004131074]}]}
    first = client.post("/api/basket", json=body).json()
    second = client.post("/api/basket", json={**body, "area": "r1"}).json()
    assert len(calls) == 1  # the town pick did not reprice
    assert first["compared_stores"] == 2 and first["eligible_stores"] == 2
    assert first["prices_as_of"] is not None and first["undated_barcodes"] == 0
    assert [s["store_id"] for s in second["area_stores"]] == ["1"]
    # Basket rows carry the feed address so clients can show it (or unknown).
    assert second["area_stores"][0]["address"] == "הרצל 5"
    assert {a["area_id"]: a.get("address") for a in first["areas"]}["r1"] == "הרצל 5"
    basket_router.CACHE.clear()
    basket_router.CORE_CACHE.clear()
