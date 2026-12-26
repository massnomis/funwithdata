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


def _pool_frame(carried_totals):
    return pd.DataFrame(
        [
            {"store_id": f"s{i}", "carried": c, "est_total": t}
            for i, (c, t) in enumerate(carried_totals)
        ]
    )


def test_comparison_pool_steps_down_until_three_stores():
    # Tel Aviv breakfast shape: 1 store at 9/11, more at 8 and 7.
    local = _pool_frame([(10, 170.2), (8, 165.0), (8, 168.0), (7, 160.0), (3, 150.0)])
    pool, used = D.comparison_pool(local, min_items=9, n_items=11)
    assert used == 8
    assert len(pool) == 3
    assert pool.iloc[0]["est_total"] == 165.0  # winner no longer the lone store


def test_comparison_pool_keeps_threshold_when_enough_stores():
    local = _pool_frame([(11, 100.0), (10, 101.0), (9, 102.0), (5, 90.0)])
    pool, used = D.comparison_pool(local, min_items=9, n_items=11)
    assert used == 9
    assert len(pool) == 3


def test_comparison_pool_floor_is_half_the_basket():
    # Even stepping down, never crown a store listing under half the basket.
    local = _pool_frame([(10, 170.2), (4, 120.0), (2, 110.0)])
    pool, used = D.comparison_pool(local, min_items=9, n_items=11)
    assert used == 6  # ceil(11/2)
    assert len(pool) == 1  # caller must warn: single-store comparison


def test_breakdown_table_fits_phone_and_keeps_hebrew():
    import ui

    html = str(
        ui.breakdown_table(
            [
                {
                    "item": "Milk · חלב",
                    "qty": 2,
                    "unit": "L",
                    "line": 12.0,
                    "typical_line": 13.0,
                    "status": "store price — cheapest of 2 options: חלב 3%",
                },
                {
                    "item": "Eggs",
                    "qty": 1,
                    "unit": "",
                    "line": float("nan"),
                    "typical_line": float("nan"),
                    "status": "no current price anywhere — left out",
                },
            ]
        )
    )
    assert "חלב" in html and "dir='auto'" in html
    assert "₪12.00" in html and "typical ₪13.00" in html
    assert "—" in html  # unpriced line, not a fake zero
    assert "<table" not in html  # two-column grid, no wide table to scroll
