"""Deal-unit audit: packaged meat is per package, produce is per kg or per unit.

The Deals page merges catalog products with produce. These tests pin the unit
labels that keep map tooltips and deal cards from mixing apples and kilos.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import catalog as C  # noqa: E402
import produce as P  # noqa: E402
from views import deals  # noqa: E402


def _meat_row():
    return {
        "barcode": 7290000552989,
        "name": "בשר טחון מובחר 500 ג",
        "name_en": "",
        "category": "meat",
        "price": 20.9,
        "typical": 34.9,
        "off": 40.1,
        "save": 14.0,
        "banner": "Ban",
        "brand": "Br",
        "store_name": "A",
        "store_en": "A",
        "city": "Tel Aviv",
        "city_en": "Tel Aviv",
        "address": "",
        "feed_at": None,
        "products": 10,
        "agree": 2,
        "area_id": "x",
        "store_id": "a",
        "confirmed": True,
        "last_changed": pd.Timestamp.now(tz="UTC"),
    }


def _produce_rows():
    base = {
        "item": "Apple",
        "kind": "fruit",
        "name": "תפוח",
        "banner": "Ban",
        "brand": "Br",
        "store_name": "A",
        "store_en": "A",
        "city": "Tel Aviv",
        "city_en": "Tel Aviv",
        "address": "",
        "feed_at": None,
        "products": 10,
        "area_id": "x",
        "updated": pd.Timestamp.now(tz="UTC"),
    }
    return pd.DataFrame(
        [
            {
                **base,
                "barcode": 111,
                "basis": "kg",
                "price": 5.0,
                "typical": 10.0,
                "off": 50.0,
                "store_id": "a",
            },
            {
                **base,
                "barcode": 111,
                "basis": "kg",
                "price": 5.2,
                "typical": 10.0,
                "off": 48.0,
                "store_id": "b",
            },
            {
                **base,
                "kind": "veg",
                "item": "Lettuce",
                "name": "חסה",
                "barcode": 222,
                "basis": "unit",
                "price": 5.0,
                "typical": 10.0,
                "off": 50.0,
                "store_id": "a",
            },
            {
                **base,
                "kind": "veg",
                "item": "Lettuce",
                "name": "חסה",
                "barcode": 222,
                "basis": "unit",
                "price": 5.2,
                "typical": 10.0,
                "off": 48.0,
                "store_id": "b",
            },
        ]
    )


def test_meat_deal_uses_per_package_unit(monkeypatch):
    meat = pd.DataFrame([_meat_row()])
    monkeypatch.setattr(C, "store_deals", lambda: meat)
    monkeypatch.setattr(P, "deals", lambda min_off=30.0: pd.DataFrame())
    out = deals._bargains(30.0)
    assert not out.empty
    assert out["category"].eq("meat").all()
    assert out["kind"].eq("product").all()
    assert out["unit"].eq("/unit").all()


def test_produce_deals_keep_kg_and_unit_separate(monkeypatch):
    monkeypatch.setattr(C, "store_deals", lambda: pd.DataFrame())
    monkeypatch.setattr(P, "deals", lambda min_off=30.0: _produce_rows())
    out = deals._bargains(30.0)
    assert not out.empty
    # The merged frame drops `basis`; the unit label is the surviving basis marker.
    pairs = set(zip(out["category"], out["unit"], strict=True))
    assert ("fruit", "/kg") in pairs
    assert ("veg", "/unit") in pairs
    assert out["kind"].eq("produce").all()


def test_all_merged_deal_units_are_explicit(monkeypatch):
    monkeypatch.setattr(C, "store_deals", lambda: pd.DataFrame([_meat_row()]))
    monkeypatch.setattr(P, "deals", lambda min_off=30.0: _produce_rows())
    out = deals._bargains(30.0)
    assert out["unit"].notna().all()
    assert set(out["unit"]) <= {"/kg", "/unit"}
