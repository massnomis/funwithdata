"""The cheapest store must read honestly: no "(feed 2)", no bare "Store 40",
no blank town. Unknowns are labelled unknown, never invented. Search
matching also ignores the geresh, so קוטג / ציפס find קוטג' / צ'יפס."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
from app.routers.products import banner_label, catalogue_results, city_label, store_label


def test_banner_label_says_price_list_not_feed():
    assert banner_label("City Market (feed 2)") == "City Market (price list 2)"
    assert banner_label("City Market (feed 3)") == "City Market (price list 3)"
    assert banner_label("Paz Yellow (other feed)") == "Paz Yellow (another price list)"
    assert banner_label("Osher Ad") == "Osher Ad"
    assert banner_label("") == "Chain name not published"
    assert banner_label(None) == "Chain name not published"


def test_store_and_city_labels_name_the_unknown():
    assert store_label("Store 40") == "Unnamed store (no. 40)"
    assert store_label("Osher Ad Tel Aviv") == "Osher Ad Tel Aviv"
    assert store_label("") == "Store name not published"
    assert store_label(None) == "Store name not published"
    assert city_label("") == "town not published"
    assert city_label(None) == "town not published"
    assert city_label("Tel Aviv") == "Tel Aviv"


def test_product_page_labels_cheapest_banners_and_stores(client, fake):
    setattr_, mod = fake
    stores = pd.DataFrame(
        [
            {
                "store_id": "1",
                "banner": "City Market (feed 2)",
                "brand": "City Market",
                "store_name": "Store 40",
                "city_en": "",
                "city_key": "",
                "price": 5.9,
            },
            {
                "store_id": "2",
                "banner": "Osher Ad",
                "brand": "Osher Ad",
                "store_name": "Osher Ad Tel Aviv",
                "city_en": "Tel Aviv",
                "city_key": "תל אביב",
                "price": 7.2,
            },
        ]
    )
    banners = pd.DataFrame(
        [
            {
                "banner": "City Market (feed 2)",
                "brand": "City Market",
                "stores": 1,
                "min": 5.9,
                "median": 5.9,
                "max": 5.9,
                "vs_typical": -19.7,
            }
        ]
    )
    pp = SimpleNamespace(
        barcode=1, name="חלב", manufacturer="", stores=stores, typical=7.35, empty=False
    )
    setattr_(mod, "product_prices", lambda bc: pp)
    setattr_(mod, "banner_summary", lambda df, typical: banners)
    body = client.get("/api/products/7290004131074").json()
    assert body["cheapest"] == {
        "banner": "City Market (price list 2)",
        "store": "Unnamed store (no. 40)",
        "city": "town not published",
        "price": 5.9,
    }
    assert body["banners"][0]["banner"] == "City Market (price list 2)"
    assert body["stores"][0]["banner"] == "City Market (price list 2)"
    assert body["stores"][0]["store_name"] == "Unnamed store (no. 40)"
    assert body["stores"][1]["store_name"] == "Osher Ad Tel Aviv"


def test_catalogue_search_ignores_the_geresh():
    rows = [
        {"barcode": "1", "name": "קוטג' 5% תנובה", "term": "קוטג'", "stores": 10},
        {"barcode": "2", "name": "צ'יפס קפוא", "term": "צ'יפס", "stores": 5},
        {"barcode": "3", "name": "חלב טרי", "term": "חלב", "stores": 9},
    ]
    assert [r["barcode"] for r in catalogue_results(rows, "קוטג")] == ["1"]
    assert [r["barcode"] for r in catalogue_results(rows, "ציפס")] == ["2"]
    assert [r["barcode"] for r in catalogue_results(rows, "קוטג׳")] == ["1"]
    assert [r["barcode"] for r in catalogue_results(rows, "חלב")] == ["3"]
