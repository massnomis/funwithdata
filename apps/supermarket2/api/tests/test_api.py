from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from app.frames import clean, records


def test_clean_turns_pandas_and_numpy_values_into_json_values():
    assert clean(float("nan")) is None
    assert clean(pd.NaT) is None
    assert clean(pd.Timestamp("2026-12-20", tz="UTC")) == "2026-12-20T00:00:00+00:00"
    assert clean(np.int64(7)) == 7
    assert clean(np.float64(1.23456789)) == 1.2346
    assert clean(float("inf")) is None


def test_clean_keeps_lists_and_arrays_as_lists():
    assert clean(np.array(["a", "b"])) == ["a", "b"]
    assert clean([np.float64(1.5), None]) == [1.5, None]


def test_records_skips_missing_columns_and_handles_empty_frames():
    df = pd.DataFrame({"a": [1, None], "b": ["x", "y"]})
    assert records(df, ["a", "missing"]) == [{"a": 1.0}, {"a": None}]
    assert records(pd.DataFrame()) == []


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "collection_queue" in body


def test_search_by_barcode_is_refused(client):
    r = client.get("/api/search", params={"q": "7290000066318"})
    assert r.status_code == 400


def test_search_returns_results_as_strings(client, fake):
    setattr_, mod = fake
    setattr_(
        mod,
        "search_products",
        lambda q: pd.DataFrame(
            [
                {
                    "barcode": 7290000066318,
                    "name": "במבה",
                    "manufacturer": "אסם",
                    "feeds": 40,
                    "score": 1,
                }
            ]
        ),
    )
    body = client.get("/api/search", params={"q": "במבה"}).json()
    assert body["count"] == 1
    assert body["results"][0]["barcode"] == "7290000066318"


def test_product_collects_when_no_price_yet(client, fake):
    # No saved prices is not a dead end: collection is queued and the
    # client polls until prices land (202), it does not get a bare 404.
    setattr_, mod = fake
    setattr_(mod, "product_prices", lambda bc: SimpleNamespace(empty=True))
    r = client.get("/api/products/7290000066318")
    assert r.status_code == 202
    assert r.json()["state"] == "collecting"


def test_product_uses_median_typical_and_sorted_stores(client, fake):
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
            },
            {
                "store_id": "2",
                "banner": "B",
                "brand": "B",
                "store_name": "S2",
                "city_en": "Y",
                "city_key": "y",
                "price": 2.5,
            },
        ]
    )
    banners = pd.DataFrame(
        [
            {
                "banner": "B",
                "brand": "B",
                "stores": 1,
                "min": 2.5,
                "median": 2.5,
                "max": 2.5,
                "vs_typical": -20.0,
            },
        ]
    )
    pp = SimpleNamespace(
        barcode=1, name="מוצר", manufacturer="", stores=stores, typical=3.25, empty=False
    )
    setattr_(mod, "product_prices", lambda bc: pp)
    setattr_(mod, "banner_summary", lambda df, typical: banners)
    body = client.get("/api/products/7290000066318").json()
    assert body["stats"]["typical"] == 3.25
    assert body["cheapest"]["price"] == 2.5
    assert [s["price"] for s in body["stores"]] == [2.5, 4.0]
    assert body["banners"][0]["banner"] == "B"


def test_upstream_error_becomes_502(client, fake):
    setattr_, mod = fake
    from osm_client import OSMError  # the stub's class

    def boom(bc):
        raise OSMError("down")

    setattr_(mod, "product_prices", boom)
    r = client.get("/api/products/7290000066318")
    assert r.status_code == 502


def test_bad_barcode_is_400(client):
    assert client.get("/api/products/abc").status_code == 400


def test_index_rows_are_filtered_by_store_count(client, fake):
    setattr_, mod = fake
    setattr_(mod, "staples_prices", lambda block=True: {})
    index_rows = pd.DataFrame(
        [
            {
                "banner": "one",
                "brand": "one",
                "items": 10,
                "stores": 1,
                "index": 90.0,
                "vs_typical": -10.0,
            },
            {
                "banner": "many",
                "brand": "many",
                "items": 12,
                "stores": 30,
                "index": 95.0,
                "vs_typical": -5.0,
            },
        ]
    )
    setattr_(mod, "price_index", lambda prices: SimpleNamespace(index=index_rows))
    body = client.get("/api/index", params={"min_stores": 5}).json()
    assert [r["banner"] for r in body["rows"]] == ["many"]


def test_unknown_api_path_is_json_404(client):
    assert client.get("/api/nope").status_code == 404


def test_stores_filters_and_counts(client, fake):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "1",
                "is_live": True,
                "city": "חיפה",
                "city_en": "Haifa",
                "brand": "A",
                "banner": "A1",
                "store_name": "סניף",
                "address": "הרצל",
                "postal": np.nan,
                "store_number": 1,
                "lat": 32.8,
                "lon": 35.0,
                "last_seen": pd.NaT,
                "location_how": "",
            },
            {
                "store_id": "2",
                "is_live": True,
                "city": "",
                "city_en": "",
                "brand": "B",
                "banner": "B1",
                "store_name": "Other",
                "address": "",
                "postal": np.nan,
                "store_number": 2,
                "lat": np.nan,
                "lon": np.nan,
                "last_seen": pd.NaT,
                "location_how": "",
            },
            {
                "store_id": "3",
                "is_live": False,
                "city": "חיפה",
                "city_en": "Haifa",
                "brand": "A",
                "banner": "A1",
                "store_name": "Gone",
                "address": "",
                "postal": np.nan,
                "store_number": 3,
                "lat": np.nan,
                "lon": np.nan,
                "last_seen": pd.NaT,
                "location_how": "",
            },
        ]
    )
    setattr_(mod, "stores_df", lambda: stores)
    body = client.get("/api/stores", params={"brand": "A"}).json()
    assert body["count"] == 1
    assert body["stores"][0]["store_id"] == "1"
    assert body["towns_count"] == 1
    assert body["truncated"] is False


def test_basket_rejects_product_without_barcode(client):
    body = {"items": [{"kind": "product", "label": "x", "qty": 1, "barcodes": []}]}
    assert client.post("/api/basket", json=body).status_code == 400


def test_basket_rejects_bad_quantity_and_empty_lists(client):
    assert client.post("/api/basket", json={"items": []}).status_code == 422
    body = {"items": [{"kind": "produce", "label": "x", "qty": 0, "key": "mango"}]}
    assert client.post("/api/basket", json=body).status_code == 422


def test_staple_history_refuses_unknown_barcode(client):
    assert client.get("/api/history/staples/123").status_code == 404


def test_wholesale_history_period_is_checked(client):
    assert client.get("/api/wholesale/1/history", params={"period": "daily"}).status_code == 422


def test_exotic_item_refuses_unknown_key(client):
    assert client.get("/api/exotic/banana").status_code == 404


def test_map_stores_labels_pin_kind_and_unknown_address(client, fake, monkeypatch):
    """A geocoded street point beats the town dot and is labelled "street";
    a town-only store is labelled "town"; a store with no placeable town
    is counted as unplaced, never pinned; blank address/town read as null."""
    from app.routers import maps

    setattr_, mod = fake
    base = {
        "is_live": True, "brand": "A", "banner": "A1", "store_name": "סניף",
        "city": "חיפה", "city_en": "Haifa", "area_id": "r1",
        "lat": 32.8, "lon": 35.0, "dot_lat": 32.81, "dot_lon": 35.01,
    }
    stores = pd.DataFrame(
        [
            {**base, "store_id": "street", "address": "הרצל 5"},
            {**base, "store_id": "town", "address": ""},
            {**base, "store_id": "lost", "address": "", "city": "", "city_en": "",
             "area_id": np.nan, "lat": np.nan, "lon": np.nan,
             "dot_lat": np.nan, "dot_lon": np.nan},
        ]
    )
    setattr_(mod, "stores_df", lambda: stores)
    monkeypatch.setattr(maps.config, "CACHE_DIR", "/cache", raising=False)
    monkeypatch.setattr(
        maps.hoods, "store_positions", lambda: {"street": [32.9, 35.1]}
    )
    body = client.get("/api/map/stores").json()
    assert body["count"] == 2
    assert body["unplaced"] == 1
    by_id = {p["id"]: p for p in body["points"]}
    assert by_id["street"]["pin"] == "street"
    assert (by_id["street"]["lat"], by_id["street"]["lon"]) == (32.9, 35.1)
    assert by_id["street"]["address"] == "הרצל 5"
    assert by_id["street"]["area_id"] == "r1"
    assert by_id["town"]["pin"] == "town"
    assert (by_id["town"]["lat"], by_id["town"]["lon"]) == (32.81, 35.01)
    assert by_id["town"]["address"] is None


def test_product_stores_carry_address_from_directory(client, fake):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {"store_id": 1, "banner": "A", "brand": "A", "store_name": "S1", "city_en": "X", "city_key": "x", "price": 4.0},
            {"store_id": 2, "banner": "B", "brand": "B", "store_name": "S2", "city_en": "Y", "city_key": "y", "price": 2.5},
        ]
    )
    banners = pd.DataFrame([{"banner": "B", "brand": "B", "stores": 1, "min": 2.5, "median": 2.5, "max": 2.5, "vs_typical": -20.0}])
    pp = SimpleNamespace(barcode=1, name="x", manufacturer="", stores=stores, typical=3.0, empty=False)
    setattr_(mod, "product_prices", lambda bc: pp)
    setattr_(mod, "banner_summary", lambda df, typical: banners)
    setattr_(mod, "stores_df", lambda: pd.DataFrame([{"store_id": "2", "address": "Herzl 1, Y"}, {"store_id": "1", "address": ""}]))
    body = client.get("/api/products/7290000066318").json()
    by_id = {str(s["store_id"]): s for s in body["stores"]}
    assert by_id["2"]["address"] == "Herzl 1, Y"
    assert by_id["1"]["address"] == ""
