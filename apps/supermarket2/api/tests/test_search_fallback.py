"""Search must answer everyday words even before their full search is collected.

The read-only API only serves a word somebody already collected into the
shared cache, so חלב / במבה / לחם / milk all 404'd while the catalogue job
searched those exact words every 12 h and threw the answers away. The
fallback answers from that catalogue, labelled as the most-sold subset.
"""

from __future__ import annotations

import pandas as pd
import pytest
from app import bridge
from app.routers.products import catalogue_results, searched_as

CATALOGUE = pd.DataFrame(
    [
        {
            "barcode": 7290004131074,
            "name": "חלב טרי 3% קרטון 1 ל' תנובה",
            "term": "חלב",
            "category": "dairy",
            "stores": 1803,
            "banners": 65,
            "typical": 7.35,
            "min": 5.9,
            "max": 7.35,
            "cheapest_banner": "Osher Ad",
            "cheapest_store": "Osher Ad Tel Aviv",
            "cheapest_city": "תל אביב-יפו",
        },
        {
            "barcode": 7290000066318,
            "name": "במבה אסם",
            "term": "במבה",
            "category": "snacks",
            "stores": 1500,
            "banners": 60,
            "typical": 4.9,
            "min": 3.9,
            "max": 5.9,
            "cheapest_banner": "Rami Levy",
            "cheapest_store": "Rami Levy",
            "cheapest_city": "ירושלים",
        },
        {
            "barcode": 7290000000001,
            "name": "שוקולד חלב פרה",
            "term": "שוקולד",
            "category": "snacks",
            "stores": 900,
            "banners": 40,
            "typical": 6.0,
            "min": 5.0,
            "max": 7.0,
            "cheapest_banner": "Shufersal",
            "cheapest_store": "Shufersal",
            "cheapest_city": "חיפה",
        },
    ]
)


@pytest.fixture
def catalogue(monkeypatch):
    monkeypatch.setattr(bridge.catalog, "products", lambda: CATALOGUE, raising=False)
    monkeypatch.setattr(bridge.catalog, "built_age", lambda: 2.0, raising=False)
    return bridge.catalog


def _not_collected(fake, name="search_products"):
    setattr_, mod = fake
    from osm_client import OSMNotFound  # the stub's class

    def boom(*args):
        raise OSMNotFound("Not collected yet: nobody has collected prices for 'חלב' yet")

    setattr_(mod, name, boom)


def test_english_words_search_under_their_hebrew_name():
    assert searched_as("milk") == "חלב"
    assert searched_as("bread") == "לחם"


def test_catalogue_results_rank_exact_term_first():
    rows = CATALOGUE.to_dict("records")
    found = catalogue_results(rows, "חלב")
    # The milk collected under חלב beats chocolate that merely contains it.
    assert [r["barcode"] for r in found] == ["7290004131074", "7290000000001"]
    assert found[0]["typical"] == 7.35
    assert catalogue_results(rows, "במבה")[0]["name"] == "במבה אסם"
    assert catalogue_results(rows, "איןמילהכזו") == []


def test_search_falls_back_to_catalogue_when_not_collected(client, fake, catalogue):
    _not_collected(fake)
    body = client.get("/api/search", params={"q": "milk"}).json()
    assert body["searched_as"] == "חלב"
    assert body["source"] == "catalogue"
    assert "most-sold" in body["note"]
    assert body["results"][0]["barcode"] == "7290004131074"
    assert body["results"][0]["typical"] == 7.35
    assert body["prices_as_of"] is not None
    assert body["results_as_of"] == body["prices_as_of"]  # list and prices are the catalogue build


def test_search_collects_honestly_when_nothing_is_collected(client, fake, catalogue):
    _not_collected(fake)
    r = client.get("/api/search", params={"q": "איןמילהכזו"})
    assert r.status_code == 202
    assert r.json()["state"] == "collecting"


def test_product_falls_back_to_catalogue_summary(client, fake, catalogue):
    _not_collected(fake, "product_prices")
    body = client.get("/api/products/7290004131074").json()
    assert body["source"] == "catalogue"
    assert body["stats"] == {
        "typical": 7.35,
        "min": 5.9,
        "max": 7.35,
        "stores": 1803,
        "banners": 65,
    }
    assert body["cheapest"]["banner"] == "Osher Ad"
    assert body["stores"] == []  # no store list is invented
    assert body["state"] == "collecting"  # full prices are being collected
    assert client.get("/api/products/7290999999999").status_code == 202


def test_store_price_falls_back_to_catalogue_matrix(client, fake, catalogue, monkeypatch):
    _not_collected(fake, "product_prices")
    rows = pd.DataFrame(
        [
            {"barcode": 7290004131074, "store_id": "s1", "chain_id": "c1", "price": 5.9},
            {"barcode": 7290004131074, "store_id": "s2", "chain_id": "c2", "price": 7.35},
        ]
    )
    monkeypatch.setattr(
        bridge.catalog, "store_price_rows", lambda bc: rows, raising=False
    )
    body = client.get(
        "/api/stores/s1/price", params={"barcode": "7290004131074"}
    ).json()
    assert body["found"] is True
    assert body["price"] == 5.9
    assert body["typical"] == 7.35
    assert body["rank"] == 1 and body["of"] == 2
    assert body["source"] == "catalogue"
    missing = client.get(
        "/api/stores/nope/price", params={"barcode": "7290004131074"}
    ).json()
    assert missing["found"] is False
