"""Paging, deal filters, and narrowing the store list to a place: all optional additions to existing routes."""

from __future__ import annotations

import pandas as pd
from app.routers import deals as deals_router


def _found(n):
    return pd.DataFrame(
        [
            {"barcode": 7290000000000 + i, "name": f"p{i}", "manufacturer": "", "feeds": 1}
            for i in range(n)
        ]
    )


def test_search_pages_past_the_first_sixty(client, fake):
    setattr_, mod = fake
    setattr_(mod, "search_products", lambda q: _found(91))
    first = client.get("/api/search", params={"q": "milk"}).json()
    assert (first["count"], first["offset"], len(first["results"])) == (91, 0, 60)
    rest = client.get("/api/search", params={"q": "milk", "offset": 60}).json()
    assert [r["name"] for r in rest["results"]] == [f"p{i}" for i in range(60, 91)]


def _deals():
    now = pd.Timestamp.now(tz="UTC")
    rows = [
        ("a", "Milk", "Alpha", 5.0, 50.0, 5.0, 1),
        ("b", "Bread", "Beta", 3.0, 40.0, 9.0, 100),
        ("c", "Milk 3%", "Beta", 9.0, 30.0, 2.0, None),
    ]
    return pd.DataFrame(
        [
            {
                "barcode": b,
                "name": n,
                "name_en": "",
                "banner": bn,
                "store_name": "S",
                "city_en": "",
                "city": "",
                "price": p,
                "off": off,
                "save": save,
                "kind": "product",
                "store_id": b,
                "updated": None if age is None else now - pd.Timedelta(days=age),
            }
            for b, n, bn, p, off, save, age in rows
        ]
    )


def _get(client, monkeypatch, **params):
    monkeypatch.setattr(
        deals_router, "_load", lambda min_off: (_deals(), pd.DataFrame(), pd.DataFrame())
    )
    monkeypatch.setattr(deals_router, "_with_coords", lambda df, stores: df)
    r = client.get("/api/deals", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_deals_keep_their_order_and_page(client, monkeypatch):
    body = _get(client, monkeypatch, limit=2, offset=2)
    assert (body["count"], body["offset"], [d["barcode"] for d in body["deals"]]) == (3, 2, ["c"])


def test_deals_sort_search_and_age(client, monkeypatch):
    def names(**p):
        return [d["barcode"] for d in _get(client, monkeypatch, **p)["deals"]]

    assert names() == ["a", "b", "c"]
    assert names(sort="price") == ["b", "a", "c"]
    assert names(sort="save") == ["b", "a", "c"]
    assert names(sort="updated") == ["a", "b", "c"]
    assert names(q="milk beta") == ["c"]
    assert names(max_age_days=30) == ["a"]


def test_store_list_can_be_narrowed_to_a_town(client, fake):
    setattr_, mod = fake
    base = {
        "is_live": True,
        "city": "x",
        "city_en": "X",
        "brand": "A",
        "banner": "A",
        "store_name": "s",
        "address": "",
    }
    setattr_(
        mod,
        "stores_df",
        lambda: pd.DataFrame(
            [{**base, "store_id": "1", "area_id": "r1"}, {**base, "store_id": "2", "area_id": "r2"}]
        ),
    )
    everything = client.get("/api/stores").json()
    assert (everything["count"], everything["placed"]) == (2, False)
    here = client.get("/api/stores", params={"area": "r2"}).json()
    assert (here["count"], here["placed"], here["stores"][0]["store_id"]) == (1, True, "2")
