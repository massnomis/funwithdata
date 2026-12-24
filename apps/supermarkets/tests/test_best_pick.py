"""Best pick: one winner, honest per-item breakdown, no delivery claim."""

import math

import data as D
import pandas as pd


def _prices(barcode, name, rows, typical):
    stores = pd.DataFrame(
        rows,
        columns=["store_id", "store_name", "banner", "brand", "city", "area_id", "address", "price"],
    )
    return D.ProductPrices(
        barcode=barcode, name=name, manufacturer="", stores=stores,
        outliers=pd.DataFrame(), typical=typical,
    )


def _result():
    milk = _prices(1, "Milk", [
        ("s1", "A", "BannerA", "BrandA", D.DEFAULT_TOWN, "", "", 6.0),
        ("s2", "B", "BannerB", "BrandB", D.DEFAULT_TOWN, "", "", 7.0),
    ], typical=6.5)
    bread = _prices(2, "Bread", [
        ("s2", "B", "BannerB", "BrandB", D.DEFAULT_TOWN, "", "", 5.0),
    ], typical=5.5)
    basket = [
        {"id": "milk", "label": "Milk", "qty": 2, "kind": "product", "barcodes": [1, 3]},
        {"id": "bread", "label": "Bread", "qty": 1, "kind": "product", "barcodes": [2]},
        {"id": "ghost", "label": "Ghost", "qty": 1, "kind": "product", "barcodes": [99]},
    ]
    milk_alt = _prices(3, "Milk 3%", [
        ("s1", "A", "BannerA", "BrandA", D.DEFAULT_TOWN, "", "", 6.5),
        ("s2", "B", "BannerB", "BrandB", D.DEFAULT_TOWN, "", "", 6.8),
    ], typical=6.5)
    return D.compute_basket(basket, {1: milk, 2: bread, 3: milk_alt})


def test_best_pick_breakdown_marks_filled_and_unpriced():
    res = _result()
    pool = res.stores[res.stores["city"] == D.DEFAULT_TOWN]
    pick = D.best_pick(res, pool)
    assert pick is not None
    # s1: 2*6 own + 5.5 filled = 17.5; s2: 2*7 + 5 = 19. s1 wins.
    assert pick["store"]["store_id"] == "s1"
    assert pick["total"] == 17.5
    assert pick["own_total"] == 12.0
    assert pick["filled_total"] == 5.5
    assert pick["delivery_included"] is False
    bd = pick["breakdown"].set_index("item")
    assert bd.loc["Milk", "status"] == "store price — cheapest of 2 options: Milk"
    assert bd.loc["Milk", "line"] == 12.0
    assert "typical" in bd.loc["Bread", "status"]
    assert bd.loc["Bread", "line"] == 5.5
    assert "left out" in bd.loc["Ghost", "status"]
    assert math.isnan(bd.loc["Ghost", "line"])
    # Breakdown sums to the headline total (unpriced excluded).
    assert bd["line"].sum(skipna=True) == pick["total"]


def test_best_pick_empty_pool_is_none():
    res = _result()
    assert D.best_pick(res, res.stores.iloc[0:0]) is None


def test_default_town_is_tel_aviv():
    assert D.DEFAULT_TOWN == "תל אביב יפו"


def test_town_default_share_link_and_fallback():
    towns = [D.DEFAULT_TOWN, "חיפה"]
    assert D.town_default(None, towns) == [D.DEFAULT_TOWN]  # old links
    assert D.town_default("", towns) == []  # shared as anywhere
    assert D.town_default("חיפה", towns) == ["חיפה"]
    assert D.town_default("nowhere", towns) == []
