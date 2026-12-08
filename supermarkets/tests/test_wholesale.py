import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import produce  # noqa: E402
import wholesale as W  # noqa: E402


def _daily(rows):
    """A daily frame as W.daily() gives it: (date, product_id, class A, premium) rows."""
    df = pd.DataFrame(rows, columns=["date", "product_id", "price_a", "price_m"])
    df["date"] = pd.to_datetime(df["date"])
    df["site"] = 1
    return df


# --- parsing the Ministry's survey --------------------------------------------------


def test_num_reads_positive_prices_and_nothing_else():
    assert W._num("12.5") == 12.5
    assert W._num(7) == 7.0
    assert np.isnan(W._num("0"))
    assert np.isnan(W._num(""))
    assert np.isnan(W._num(None))
    assert np.isnan(W._num("n/a"))


def test_daily_rows_parses_survey_rows():
    rows = [
        {
            "date": "2026-12-03T00:00:00",
            "product_id": "5",
            "name": " עגבניה ",
            "type": "2",
            "dailypricea": "9.5",
            "dailypricem": "0",
        },
        {
            "date": "2026-12-03T00:00:00",
            "product_id": 6,
            "name": "חסה",
            "type": 2,
            "dailypricea": None,
            "dailypricem": "4.2",
        },
    ]
    df = W._daily_rows(rows, site=1)
    assert list(df["product_id"]) == [5, 6]
    assert df.loc[0, "name"] == "עגבניה"
    assert df.loc[0, "date"] == pd.Timestamp("2026-12-03")
    assert df.loc[0, "price_a"] == 9.5
    assert np.isnan(df.loc[0, "price_m"])
    assert np.isnan(df.loc[1, "price_a"])
    assert df.loc[1, "price_m"] == 4.2
    assert set(df["site"]) == {1}


# --- grade and index ----------------------------------------------------------------


def test_series_uses_class_a_only_where_most_days_have_it(monkeypatch):
    days = pd.date_range("2026-11-01", periods=4, freq="D")
    rows = [(d, 1, 10.0, 7.0) for d in days]  # class A every day
    rows += [(days[0], 2, np.nan, 5.0), (days[1], 2, 9.0, 5.0)]  # class A on 1 day of 4
    rows += [(days[2], 2, np.nan, 5.0), (days[3], 2, np.nan, 5.0)]
    s = W.series(_daily(rows))
    assert set(s.loc[s["product_id"] == 1, "price"]) == {10.0}
    assert set(s.loc[s["product_id"] == 2, "price"]) == {5.0}


def test_index_is_the_median_of_each_items_ratio_to_its_own_average(monkeypatch):
    days = pd.to_datetime(["2026-11-01", "2026-11-02", "2026-11-03"])
    # Item 1 averages 10 and item 2 averages 20; both move by the same share each day.
    rows = []
    for d, p1, p2 in zip(days, [8.0, 10.0, 12.0], [16.0, 20.0, 24.0], strict=True):
        rows += [(d, 1, p1, np.nan), (d, 2, p2, np.nan)]
    monkeypatch.setattr(W, "daily", lambda site=1: _daily(rows))
    ix = W.index(1, min_products=2)
    assert list(ix["index"]) == pytest.approx([80.0, 100.0, 120.0])
    assert list(ix["products"]) == [2, 2, 2]


def test_index_needs_enough_items_on_a_day(monkeypatch):
    rows = [("2026-11-01", 1, 8.0, np.nan), ("2026-11-01", 2, 16.0, np.nan)]
    monkeypatch.setattr(W, "daily", lambda site=1: _daily(rows))
    assert W.index(1, min_products=3).empty


# --- the wholesale week -------------------------------------------------------------


def test_week_price_is_the_median_of_the_last_seven_days(monkeypatch):
    rows = [
        ("2026-11-20", 1, 100.0, np.nan),  # before the week: ignored
        ("2026-11-27", 1, 10.0, np.nan),
        ("2026-12-01", 1, 12.0, np.nan),
        ("2026-12-03", 1, 14.0, np.nan),
    ]
    monkeypatch.setattr(W, "daily", lambda site=1: _daily(rows))
    week = W._week_prices(1)
    assert week.loc[1] == pytest.approx(12.0)


# --- market against shelf -----------------------------------------------------------


def _latest(rows):
    return pd.DataFrame(rows)


def test_markup_compares_the_week_with_the_shelf_and_leaves_out_cherry_and_pumpkin(
    monkeypatch,
):
    latest = _latest(
        [
            {
                "product_id": 1,
                "name": "עגבניות אשכולות",
                "key": "tomato",
                "basis": "kg",
                "price": 14.0,
                "year": 9.0,
            },
            {
                "product_id": 2,
                "name": "עגבניות שרי אשכולות",
                "key": "tomato",
                "basis": "kg",
                "price": 30.0,
                "year": 20.0,
            },
            {
                "product_id": 3,
                "name": "דלעת",
                "key": "pumpkin",
                "basis": "kg",
                "price": 3.0,
                "year": 3.0,
            },
            {
                "product_id": 4,
                "name": "מלפפון",
                "key": "cucumber",
                "basis": "kg",
                "price": 5.0,
                "year": 5.0,
            },
        ]
    )
    rows = [
        ("2026-11-27", 1, 10.0, np.nan),
        ("2026-12-01", 1, 12.0, np.nan),
        ("2026-12-03", 1, 14.0, np.nan),
        ("2026-12-03", 2, 30.0, np.nan),
        ("2026-12-03", 3, 3.0, np.nan),
        ("2026-12-03", 4, 5.0, np.nan),
    ]
    shelf = pd.DataFrame(
        [
            {"key": "tomato", "basis": "kg", "shelf": 18.0, "shelf_low": 17.0, "stores": 50},
            {"key": "pumpkin", "basis": "kg", "shelf": 9.0, "shelf_low": 8.0, "stores": 50},
            {"key": "cucumber", "basis": "kg", "shelf": 6.0, "shelf_low": 5.5, "stores": 50},
        ]
    )
    monkeypatch.setattr(W, "latest", lambda site=1: latest)
    monkeypatch.setattr(W, "daily", lambda site=1: _daily(rows))
    monkeypatch.setattr(W, "shelf_prices", lambda: shelf)

    m = W.markup(1)
    assert list(m["key"]) == ["tomato", "cucumber"]  # pumpkin is not comparable
    tomato = m.iloc[0]
    # Cherry tomatoes are out, and the variety's wholesale price is its week median (12).
    assert tomato["wholesale"] == pytest.approx(12.0)
    assert tomato["markup"] == pytest.approx(50.0)
    assert m.iloc[1]["markup"] == pytest.approx(20.0)


def test_markup_drops_a_shelf_price_under_the_wholesale_one(monkeypatch):
    latest = _latest(
        [
            {
                "product_id": 4,
                "name": "מלפפון",
                "key": "cucumber",
                "basis": "kg",
                "price": 5.0,
                "year": 5.0,
            }
        ]
    )
    rows = [("2026-12-03", 4, 5.0, np.nan)]
    shelf = pd.DataFrame(
        [{"key": "cucumber", "basis": "kg", "shelf": 4.0, "shelf_low": 4.0, "stores": 50}]
    )
    monkeypatch.setattr(W, "latest", lambda site=1: latest)
    monkeypatch.setattr(W, "daily", lambda site=1: _daily(rows))
    monkeypatch.setattr(W, "shelf_prices", lambda: shelf)
    assert W.markup(1).empty


# --- the shelf side -----------------------------------------------------------------


def _shelf_rows(name, stores, price=6.0, organic=False, key="onion"):
    return [
        {
            "key": key,
            "name": name,
            "basis": "kg",
            "store_id": f"s{i}",
            "price": price,
            "organic": organic,
        }
        for i in range(stores)
    ]


def test_shelf_prices_need_enough_stores_and_leave_out_organic_and_cherry(monkeypatch):
    rows = _shelf_rows("בצל יבש", 41)
    rows += _shelf_rows("בצל אורגני", 1, price=1.0, organic=True)
    rows += _shelf_rows("עגבניות שרי", 41, price=30.0, key="tomato")  # cherry
    rows += _shelf_rows("עגבניות אשכולות", 3, price=9.0, key="tomato")  # too few stores
    monkeypatch.setattr(produce, "prices", lambda: pd.DataFrame(rows))

    shelf = W.shelf_prices()
    assert list(shelf["key"]) == ["onion"]
    assert shelf.iloc[0]["shelf"] == pytest.approx(6.0)
    assert shelf.iloc[0]["stores"] == 41


def test_shelf_prices_are_the_cheapest_per_store_then_the_median(monkeypatch):
    rows = [
        {
            "key": "onion",
            "name": "בצל יבש",
            "basis": "kg",
            "store_id": f"s{i}",
            "price": p,
            "organic": False,
        }
        for i in range(40)
        for p in (4.0, 8.0)  # two prices in each store: the cheaper one counts
    ]
    monkeypatch.setattr(produce, "prices", lambda: pd.DataFrame(rows))
    shelf = W.shelf_prices()
    assert shelf.iloc[0]["shelf"] == pytest.approx(4.0)
