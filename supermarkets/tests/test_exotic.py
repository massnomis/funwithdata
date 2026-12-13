import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import exotic as E  # noqa: E402
from categories import PRODUCE_BY_KEY  # noqa: E402


def _summ(rows):
    """A produce.summary() frame with just the columns the line-up reads."""
    return pd.DataFrame(
        [
            {
                "key": k,
                "item": PRODUCE_BY_KEY[k].en,
                "typical": t,
                "stores": s,
                "chains": 3,
                "basis": "kg",
            }
            for k, t, s in rows
        ]
    )


def _std(rows):
    """Store rows as produce.main_basis(produce.standard()) gives them."""
    return pd.DataFrame(
        rows, columns=["key", "brand", "store_id", "store_name", "city", "price", "basis"]
    )


# --- line-up and featured -----------------------------------------------------------


def test_lineup_keeps_unpriced_fruit_and_marks_them():
    line = E.lineup(_summ([("mango", 25.0, 120), ("tomato", 6.0, 900)]))
    assert line["key"].tolist() == list(E.EXOTIC_KEYS)  # everyday produce left out
    mango = line.set_index("key").loc["mango"]
    assert bool(mango["priced"]) and mango["typical"] == 25.0
    dragon = line.set_index("key").loc["dragonfruit"]
    assert not bool(dragon["priced"]) and np.isnan(dragon["typical"])


def test_lineup_with_no_produce_data_lists_every_fruit_unpriced():
    line = E.lineup(pd.DataFrame())
    assert len(line) == len(E.EXOTIC_KEYS)
    assert not line["priced"].any()


def test_featured_puts_dragon_fruit_first_even_unpriced_then_widest_sold():
    line = E.lineup(
        _summ([("mango", 25.0, 120), ("kiwi", 18.0, 400), ("lychee", 40.0, 30), ("guava", 15, 60)])
    )
    assert E.featured(line) == ["dragonfruit", "kiwi", "mango", "guava"]


def test_featured_fills_up_when_little_is_priced():
    line = E.lineup(_summ([("mango", 25.0, 120)]))
    picks = E.featured(line)
    assert picks[:2] == ["dragonfruit", "mango"]
    assert len(picks) == E.FEATURED_COUNT


# --- shelf prices ---------------------------------------------------------------------


def test_chain_prices_cheapest_chain_first_with_its_cheapest_store():
    std = _std(
        [
            ("mango", "Shufersal", "s1", "Dizengoff", "תל אביב", 30.0, "kg"),
            ("mango", "Shufersal", "s2", "Herzl", "חיפה", 20.0, "kg"),
            ("mango", "Rami Levy", "r1", "Talpiot", "ירושלים", 15.0, "kg"),
            ("kiwi", "Rami Levy", "r1", "Talpiot", "ירושלים", 9.0, "kg"),
        ]
    )
    out = E.chain_prices(std, "mango")
    assert out["brand"].tolist() == ["Rami Levy", "Shufersal"]
    sh = out.set_index("brand").loc["Shufersal"]
    assert sh["stores"] == 2 and sh["min"] == 20.0 and sh["median"] == 25.0
    assert sh["store"] == "Herzl" and sh["city"] == "חיפה"
    # The typical across all mango stores is 20: Rami Levy is 25% under it.
    assert out.set_index("brand").loc["Rami Levy", "vs"] == -25.0


def test_chain_prices_for_an_unpriced_fruit_is_empty():
    assert E.chain_prices(_std([]), "dragonfruit").empty


def test_store_prices_filters_by_town_and_sorts():
    std = _std(
        [
            ("mango", "A", "a1", "One", "תל אביב", 30.0, "kg"),
            ("mango", "A", "a2", "Two", "תל אביב", 22.0, "kg"),
            ("mango", "B", "b1", "Three", "חיפה", 10.0, "kg"),
        ]
    )
    assert E.store_prices(std, "mango")["store_id"].tolist() == ["b1", "a2", "a1"]
    assert E.store_prices(std, "mango", "תל אביב")["store_id"].tolist() == ["a2", "a1"]


def test_carriers_share_is_of_the_chains_priced_stores():
    prices = pd.DataFrame(
        {
            "key": ["mango", "mango", "tomato", "tomato", "tomato", "kiwi"],
            "brand": ["A", "A", "A", "A", "B", "B"],
            "store_id": ["a1", "a2", "a3", "a4", "b1", "b1"],
        }
    )
    c = E.carriers(prices).set_index(["key", "brand"])
    assert c.loc[("mango", "A"), "stores"] == 2
    assert c.loc[("mango", "A"), "share"] == 50.0  # 2 of chain A's 4 priced stores
    assert c.loc[("kiwi", "B"), "share"] == 100.0
    assert ("tomato", "A") not in c.index  # not exotic
    prof = E.chain_profile(E.carriers(prices)).set_index("brand")
    assert prof.loc["A", "fruits"] == 1 and prof.loc["B", "fruits"] == 1


# --- wholesale and markup -----------------------------------------------------------------


def _latest(rows, day="2026-12-10"):
    return pd.DataFrame(
        [
            {"key": k, "basis": b, "price": p, "year": y, "name": n, "date": pd.Timestamp(day)}
            for k, b, p, y, n in rows
        ]
    )


def test_market_prices_per_market_median_over_varieties():
    lat1 = _latest(
        [
            ("mango", "kg", 10.0, 12.0, "מנגו מאיה"),
            ("mango", "kg", 14.0, 12.0, "מנגו קית"),
            ("tomato", "kg", 4.0, 4.0, "עגבניה"),
            ("kiwi", "kg", np.nan, 9.0, "קיווי"),
        ]
    )
    lat2 = _latest([("mango", "kg", 15.0, 15.0, "מנגו")], day="2026-12-08")
    m = E.market_prices({1: lat1, 2: lat2}).set_index(["market", "key"])
    assert m.loc[("Tzrifin", "mango"), "wholesale"] == 12.0
    assert m.loc[("Tzrifin", "mango"), "varieties"] == 2
    assert m.loc[("Tzrifin", "mango"), "vs_year"] == 0.0
    assert m.loc[("Jerusalem", "mango"), "wholesale"] == 15.0
    assert ("Tzrifin", "tomato") not in m.index
    assert ("Tzrifin", "kiwi") not in m.index  # no price on the day


def test_market_prices_with_no_survey_is_empty_with_columns():
    m = E.market_prices({1: pd.DataFrame(), 2: None})
    assert m.empty and "wholesale" in m.columns


def test_shelf_floor_uses_each_stores_cheapest_non_organic_and_needs_enough_stores():
    rows = []
    for i in range(6):
        rows.append(("mango", "kg", f"s{i}", 20.0 + i, False))
        rows.append(("mango", "kg", f"s{i}", 50.0, False))  # a dearer variety at the same store
        rows.append(("mango", "kg", f"s{i}", 5.0, True))  # organic: left out
    rows += [("lychee", "kg", "x1", 40.0, False)]  # one store only
    prices = pd.DataFrame(rows, columns=["key", "basis", "store_id", "price", "organic"])
    s = E.shelf_floor(prices).set_index("key")
    assert s.loc["mango", "shelf"] == 22.5  # median of 20..25
    assert s.loc["mango", "stores"] == 6
    assert "lychee" not in s.index


def test_markups_same_basis_only_and_explains_what_doesnt_compare():
    market = pd.DataFrame(
        [
            {"site": 1, "market": "Tzrifin", "key": "mango", "basis": "kg", "wholesale": 10.0},
            {"site": 1, "market": "Tzrifin", "key": "kiwi", "basis": "kg", "wholesale": 30.0},
            {"site": 1, "market": "Tzrifin", "key": "pineapple", "basis": "kg", "wholesale": 8.0},
            {"site": 1, "market": "Tzrifin", "key": "papaya", "basis": "unit", "wholesale": 5.0},
        ]
    )
    shelf = pd.DataFrame(
        [
            {"key": "mango", "basis": "kg", "shelf": 25.0, "stores": 50},
            {"key": "kiwi", "basis": "kg", "shelf": 20.0, "stores": 50},
            {"key": "pineapple", "basis": "kg", "shelf": 16.0, "stores": 50},
            {"key": "papaya", "basis": "kg", "shelf": 12.0, "stores": 50},
        ]
    )
    m = E.markups(market, shelf).set_index("key")
    assert m.loc["mango", "markup"] == 150.0
    assert m.loc["mango", "gap"] == 15.0
    assert m.loc["mango", "share"] == 40.0
    assert np.isnan(m.loc["kiwi", "markup"]) and "units differ" in m.loc["kiwi", "note"]
    assert np.isnan(m.loc["pineapple", "markup"]) and m.loc["pineapple", "note"]
    assert "papaya" not in m.index  # per unit at the market, per kilo on the shelf


# --- trends and seasons ---------------------------------------------------------------------


def test_market_trend_median_over_the_fruits_varieties_on_one_basis():
    s = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02"]),
            "name": ["מנגו מאיה", "מנגו קית", "מנגו מאיה", "עגבניה"],
            "price": [10.0, 14.0, 11.0, 4.0],
        }
    )
    t = E.market_trend(s, "mango", "kg")
    assert t["wholesale"].tolist() == [12.0, 11.0]
    assert E.market_trend(s, "dragonfruit", "kg").empty


def test_market_months_and_cheapest_months():
    days = pd.date_range("2026-01-01", "2026-12-31", freq="D")
    price = np.where(days.month.isin([7, 8, 9]), 8.0, 20.0)
    trend = pd.DataFrame({"date": days, "wholesale": price})
    months = E.market_months(trend)
    assert len(months) == 12
    assert months.set_index("month").loc[8, "price"] == 8.0
    assert months.set_index("month").loc[8, "vs"] == -60.0
    assert E.cheapest_months(months) == [7, 8, 9]


def test_market_months_needs_enough_days():
    trend = pd.DataFrame(
        {"date": pd.to_datetime(["2026-03-01", "2026-03-02"]), "wholesale": [5, 6]}
    )
    assert E.market_months(trend).empty
    assert E.cheapest_months(E.market_months(trend)) == []


def test_shelf_trend_picks_one_fruit_and_basis():
    hist = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-02", "2026-12-01", "2026-12-01"]),
            "key": ["mango", "mango", "kiwi"],
            "basis": ["kg", "kg", "kg"],
            "typical": [24.0, 25.0, 9.0],
            "cheapest_chain": [19.0, 20.0, 7.0],
        }
    )
    t = E.shelf_trend(hist, "mango", "kg")
    assert t["typical"].tolist() == [25.0, 24.0]
    assert E.shelf_trend(pd.DataFrame(), "mango", "kg").empty


def test_every_exotic_key_is_in_the_produce_catalogue():
    assert all(k in PRODUCE_BY_KEY for k in E.EXOTIC_KEYS)
    assert E.FEATURED_FIRST in E.EXOTIC_KEYS


def test_market_cell_uses_shop_unit_and_labels_other_units():
    market = pd.DataFrame(
        [
            {"site": 1, "key": "pineapple", "basis": "kg", "wholesale": 21.0},
            {"site": 1, "key": "pineapple", "basis": "unit", "wholesale": 26.0},
            {"site": 1, "key": "passion", "basis": "kg", "wholesale": 39.0},
            {"site": 2, "key": "mango", "basis": "kg", "wholesale": 12.0},
        ]
    )
    assert E.market_cell(market, "pineapple", "unit") == "₪26.00"
    assert E.market_cell(market, "pineapple", "kg") == "₪21.00"
    assert E.market_cell(market, "passion", "unit") == "₪39.00/kg"
    assert E.market_cell(market, "mango", "kg") == "—"
    assert E.market_cell(market.iloc[0:0], "mango", "kg") == "—"


def test_cells_show_a_dash_for_missing_values():
    assert E.money_cell(None) == "—"
    assert E.money_cell(float("nan")) == "—"
    assert E.money_cell(12.5) == "₪12.50"
    assert E.pct_cell(np.nan) == "—"
    assert E.pct_cell(28.4) == "+28%"
    assert E.pct_cell(-3.0) == "−3%"


# --- the per-kilo tile ------------------------------------------------------------------


def test_kilo_tile_says_typical_and_names_the_cheapest_store():
    summ = _summ([("kiwi", 16.9, 400), ("mango", 25.0, 120)])
    summ["min"] = [10.0, 19.9]
    summ["cheapest_store_banner"] = ["Rami Levy", "Shufersal"]
    summ["cheapest_store"] = ["Talpiot", "Deal"]
    summ["cheapest_store_city"] = ["Jerusalem", "Haifa"]
    label, value, note = E.kilo_tile(E.lineup(summ))
    assert label == "Lowest typical per kilo"  # never "Cheapest": it is the median store
    assert value == "₪16.90"
    assert note.startswith("Kiwi")
    assert "₪10.00" in note and "Rami Levy, Talpiot, Jerusalem" in note


def test_kilo_tile_skips_per_unit_fruit_and_copes_with_nothing_priced():
    summ = _summ([("kiwi", 16.9, 400), ("pineapple", 9.0, 300)])
    summ.loc[summ["key"] == "pineapple", "basis"] = "unit"
    _, value, note = E.kilo_tile(E.lineup(summ))
    assert value == "₪16.90" and note.startswith("Kiwi")  # no "min" column: no store part
    assert "cheapest store" not in note
    assert E.kilo_tile(E.lineup(pd.DataFrame()))[1:] == ("—", None)
