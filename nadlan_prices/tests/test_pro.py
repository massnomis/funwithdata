from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pro


def _deals(town="A", n=12, start="2023-01-01", step_days=75):
    dates = pd.date_range(start, periods=n, freq=f"{step_days}D")
    amounts = np.linspace(1_800_000, 2_400_000, n)
    return pd.DataFrame(
        {
            "settlement": [town] * n,
            "settlement_code": ["1"] * n,
            "date": dates,
            "quarter": dates.to_period("Q").start_time,
            "deal_year": dates.year,
            "amount": amounts,
            "area_sqm": [90.0] * n,
            "rooms": [4.0] * n,
            "rooms_b": ["4"] * n,
            "year_built": [2000.0] * n,
            "ppm": amounts / 90.0,
            "addresses": ["הרצל 5"] * n,
        }
    )


def test_primary_street_removes_house_number_and_takes_first():
    assert pro.primary_street("הרצל 5") == "הרצל"
    assert pro.primary_street("נשר 1; נשר 3; נשר 5") == "נשר"
    assert pro.primary_street("דרך מנחם בגין 12ב") == "דרך מנחם בגין"
    assert pro.primary_street(None) is None


def test_purchase_tax_is_progressive():
    assert pro.purchase_tax(1_500_000) == 0
    assert pro.purchase_tax(2_500_000) == pytest.approx(20_149.6, abs=1)
    assert pro.purchase_tax(0) == 0


def test_mortgage_and_irr():
    zero = pro.mortgage_schedule(1_000_000, 0, 10)
    assert zero["payment"] == pytest.approx(1_000_000 / 120)
    assert zero["schedule"]["balance"].iloc[-1] == pytest.approx(0, abs=1)
    loan = pro.mortgage_schedule(1_000_000, 4.5, 10)
    assert loan["payment"] > 0
    assert loan["schedule"]["interest"].sum() > 0
    assert pro.irr([-100, 110]) == pytest.approx(0.10, abs=0.01)
    assert pro.irr([-100, -10]) is None


def test_investment_scenario_returns_metrics():
    res = pro.investment_scenario(2_500_000, 7_000, 25, 4.5, 25, 10, 2, 2, 4, 8, 6, 30_000)
    assert res["initial_cash"] > res["down_payment"]
    assert res["gross_yield_pct"] == pytest.approx(3.36, abs=0.01)
    assert res["net_yield_pct"] > 0
    assert res["irr"] is not None
    assert len(res["cashflows"]) == 10
    assert res["sale_price"] > 0


def test_valuation_comps_and_backtest():
    d = _deals()
    r = pro.valuation_comps(d, "A", 4, 90, 2000)
    assert r["status"] == "ok"
    assert r["estimate"] > 1_500_000
    assert r["low"] <= r["estimate"] <= r["high"]
    assert r["n"] == 12
    bt = pro.valuation_backtest(d, "A", max_sample=5)
    assert bt["n"] > 0
    assert 0 <= bt["median_abs_pct"] < 1
    assert pro.valuation_comps(d, "missing", 4, 90, 2000)["status"] == "no_town"


def test_repeat_sales_index_uses_matching_units():
    rows = []
    for addr, base in [("A 1", 100.0), ("B 2", 120.0), ("C 3", 90.0)]:
        for i, dt in enumerate(pd.date_range("2023-01-01", periods=5, freq="180D")):
            rows.append(
                {
                    "settlement": "A", "addresses": addr, "area_sqm": 90.0, "rooms_b": "4",
                    "year_built": 2000.0, "date": dt, "quarter": dt.to_period("Q").start_time,
                    "amount": 1_000_000 * (1.05**i), "ppm": 10_000 * (1.05**i),
                }
            )
    res = pro.repeat_sales_index(pd.DataFrame(rows), "A")
    assert res is not None
    assert res["pairs"] >= 8
    idx = res["index"]
    assert idx["index"].iloc[-1] > idx["index"].iloc[0]
    assert (idx["low"] <= idx["index"]).all()
    assert (idx["high"] >= idx["index"]).all()


def test_momentum_table_uses_latest_complete_year():
    ly = pd.DataFrame(
        {
            "settlement_code": ["1", "1", "2", "2", "1"],
            "year": [2024, 2025, 2024, 2025, 2026],
            "name": ["A", "A", "B", "B", "A"],
            "clean_sales": [20, 25, 15, 15, 1],
            "median_ppm_nis": [10_000, 11_000, 20_000, 19_000, 12_000],
        }
    )
    table, complete = pro.momentum_table(ly)
    assert complete == 2025
    assert set(table["town"]) == {"A", "B"}
    a = table.set_index("town").loc["A"]
    assert a["price_change_pct"] == pytest.approx(10.0)


def test_street_premiums_need_enough_deals():
    d = _deals(n=12)
    d.loc[:5, "addresses"] = "הרצל 5"
    d.loc[6:, "addresses"] = "אחרת 2"
    d.loc[6:, "ppm"] = d.loc[6:, "ppm"] * 0.8
    out = pro.street_premiums(d, "A", months=60, min_deals=5)
    assert set(out["street"]) == {"הרצל", "אחרת"}
    assert out.iloc[0]["premium_pct"] > out.iloc[-1]["premium_pct"]


def test_watchlist_roundtrip_and_alert(tmp_path):
    path = tmp_path / "watchlist.json"
    d = _deals(n=12, start="2024-01-01", step_days=60)
    items = pro.watchlist_add([], d, "A", 5.0)
    assert len(items) == 1
    pro.watchlist_save(items, path)
    loaded = pro.watchlist_load(path)
    assert loaded[0]["town"] == "A"
    # Add a later sale: it should show as new since the baseline.
    extra = _deals(n=1, start="2026-10-01")
    extra["date"] = pd.Timestamp("2026-10-01")
    out = pro.watchlist_evaluate(loaded, pd.concat([d, extra], ignore_index=True))
    assert out.iloc[0]["new_deals"] >= 1
    assert bool(out.iloc[0]["alert"])


def test_data_quality_reads_sqlite(tmp_path):
    path = tmp_path / "x.sqlite"
    import sqlite3
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE deals (date TEXT, rooms REAL, year_built INTEGER, addresses TEXT, gush TEXT)"
    )
    conn.executemany(
        "INSERT INTO deals VALUES (?, ?, ?, ?, ?)",
        [("2025-01-01", 4, 2000, "a", "1"), ("2025-02-01", None, 0, None, None)],
    )
    conn.commit()
    conn.close()
    q = pro.data_quality(path)
    assert q["rows"] == 2
    assert q["missing_rooms_pct"] == 50
    assert q["first_date"] == "2025-01-01"
