from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
from app.errors import NOT_FOUND, PRODUCT_NOT_FOUND, UNAVAILABLE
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
    assert client.get("/api/health").json() == {"status": "ok"}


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


def test_product_404_when_no_price(client, fake):
    setattr_, mod = fake
    setattr_(mod, "product_prices", lambda bc: SimpleNamespace(empty=True))
    r = client.get("/api/products/7290000066318")
    assert r.status_code == 404
    assert r.json()["detail"] == PRODUCT_NOT_FOUND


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


def test_non_product_upstream_errors_are_neutral_and_bilingual(client, fake):
    setattr_, mod = fake
    from osm_client import OSMError, OSMNotFound  # the stub's classes

    def boom():
        raise OSMError("down")

    setattr_(mod, "brands_df", boom)
    r = client.get("/api/brands")
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert detail == UNAVAILABLE
    assert detail["en"] and detail["he"]
    assert "משהו השתבש" in detail["he"]
    # The page already says "Couldn't load chains:"; the API must not repeat that prefix
    # or talk about products/prices on a chains endpoint.
    for phrase in ("couldn't load", "price", "product", "barcode"):
        assert phrase not in f"{detail['en']} {detail['he']}".lower()

    def missing():
        raise OSMNotFound("missing")

    setattr_(mod, "brands_df", missing)
    r = client.get("/api/brands")
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert detail == NOT_FOUND
    assert detail["en"] and detail["he"]
    assert "עדיין לא זמין" in detail["he"]
    for phrase in ("price", "product", "barcode"):
        assert phrase not in f"{detail['en']} {detail['he']}".lower()


def test_product_upstream_404_keeps_product_and_barcode_guidance(client, fake):
    setattr_, mod = fake
    from osm_client import OSMNotFound  # the stub's class

    def missing(bc):
        raise OSMNotFound("missing")

    setattr_(mod, "product_prices", missing)
    r = client.get("/api/products/7290000066318")
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert detail == PRODUCT_NOT_FOUND
    assert "product" in detail["en"].lower() and "barcode" in detail["en"].lower()
    assert detail["en"] and detail["he"]
    assert "נסו מוצר אחר או ברקוד" in detail["he"]
    assert "couldn't load" not in f"{detail['en']} {detail['he']}".lower()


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


def test_brand_freshness_failure_is_neutral_bilingual_and_logged(client, fake, caplog):
    setattr_, mod = fake
    setattr_(
        mod,
        "brands_df",
        lambda: pd.DataFrame(
            [
                {
                    "brand": "A",
                    "stores": 2,
                    "banners": 1,
                    "cities": 1,
                    "per_store": 2.0,
                    "last_update": pd.Timestamp.now(tz="UTC"),
                }
            ]
        ),
    )
    setattr_(
        mod,
        "chains_df",
        lambda: pd.DataFrame(
            [{"brand": "A", "banner": "A1", "stores": 2, "is_real": True, "chain_id": "c1"}]
        ),
    )
    setattr_(
        mod,
        "stores_df",
        lambda: pd.DataFrame(
            [
                {
                    "store_id": "1",
                    "is_live": True,
                    "city": "חיפה",
                    "city_en": "Haifa",
                    "brand": "A",
                    "banner": "A1",
                    "store_name": "S",
                    "is_real": True,
                    "address": "",
                    "postal": np.nan,
                    "store_number": 1,
                    "lat": 32.8,
                    "lon": 35.0,
                    "last_seen": pd.NaT,
                    "location_how": "",
                }
            ]
        ),
    )
    setattr_(
        mod,
        "area_summary",
        lambda stores: pd.DataFrame(columns=["area", "stores", "places", "lat", "lon"]),
    )

    def boom():
        raise RuntimeError("secret upstream detail /tmp/private token=abc")

    setattr_(mod, "pipeline", boom)
    setattr_(mod, "staples_prices", lambda block=True: {})
    setattr_(
        mod,
        "price_index",
        lambda prices: SimpleNamespace(
            index=pd.DataFrame(
                columns=["brand", "banner", "items", "stores", "index", "vs_typical"]
            )
        ),
    )

    with caplog.at_level(logging.WARNING):
        r = client.get("/api/brands/A")
    assert r.status_code == 200
    body = r.json()
    assert body["warnings"] == [
        {
            "en": "Feed freshness is unavailable right now.",
            "he": "מידע על עדכניות הנתונים אינו זמין כרגע.",
        }
    ]
    text = json.dumps(body, ensure_ascii=False)
    for leaked in ("secret upstream detail", "RuntimeError", "/tmp/private", "token=abc"):
        assert leaked not in text
    assert "feed freshness unavailable for brand A" in caplog.text
    assert "secret upstream detail" in caplog.text  # the cause is in the server log only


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
    r = client.get("/api/history/staples/123")
    assert r.status_code == 404
    assert r.json()["detail"] == {
        "en": "Not one of the staples.",
        "he": "פריט זה אינו אחד ממוצרי היסוד.",
    }


def test_wholesale_history_period_is_checked(client):
    assert client.get("/api/wholesale/1/history", params={"period": "daily"}).status_code == 422


def test_exotic_item_refuses_unknown_key(client):
    r = client.get("/api/exotic/banana")
    assert r.status_code == 404
    assert r.json()["detail"] == {
        "en": "Not an exotic fruit on this page.",
        "he": "פרי אקזוטי זה אינו בעמוד הזה.",
    }


def test_visitor_errors_are_structured_bilingual_pairs(client, fake):
    for r, status in (
        (client.get("/api/products/abc"), 400),
        (client.get("/api/search", params={"q": "7290000066318"}), 400),
        (client.get("/api/history/staples/123"), 404),
        (client.get("/api/exotic/banana"), 404),
        (
            client.post(
                "/api/basket", json={"items": [{"kind": "product", "label": "x", "qty": 1}]}
            ),
            400,
        ),
    ):
        assert r.status_code == status
        detail = r.json()["detail"]
        assert set(detail) == {"en", "he"}, detail
        assert detail["en"].strip() and detail["he"].strip()
        assert " · " not in detail["en"] and " · " not in detail["he"]


def test_pipeline_timeline_errors_are_structured_bilingual(client, fake):
    setattr_, mod = fake
    from osm_client import OSMError  # the stub's class

    def boom(*args, **kwargs):
        raise OSMError("down")

    setattr_(mod, "files_timeline", boom)
    setattr_(mod, "rows_timeline", boom)
    r = client.get("/api/pipeline")
    assert r.status_code == 200
    assert r.json()["timeline_errors"] == [
        {
            "en": "The file timeline is unavailable right now.",
            "he": "ציר הזמן של הקבצים אינו זמין כרגע.",
        },
        {
            "en": "The row timeline is unavailable right now.",
            "he": "ציר הזמן של השורות אינו זמין כרגע.",
        },
    ]


def test_history_upstream_error_is_structured_bilingual(client, monkeypatch):
    from app.logic import over
    from app.routers import history as history_router

    def boom(*args, **kwargs):
        raise over.OverError("over down")

    monkeypatch.setattr(history_router.O, "search", boom)
    r = client.get("/api/history/shelf/search", params={"q": "milk"})
    assert r.status_code == 502
    assert r.json()["detail"] == {
        "en": "over.org.il did not answer just now. Try again in a minute.",
        "he": "over.org.il לא ענה כרגע. נסו שוב בעוד דקה.",
    }
