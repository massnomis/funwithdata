import numpy as np
import pandas as pd
import pro
import pytest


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
    for addr in ["A 1", "B 2", "C 3"]:
        for i, dt in enumerate(pd.date_range("2023-01-01", periods=5, freq="180D")):
            rows.append(
                {
                    "settlement": "A",
                    "addresses": addr,
                    "area_sqm": 90.0,
                    "rooms_b": "4",
                    "year_built": 2000.0,
                    "date": dt,
                    "quarter": dt.to_period("Q").start_time,
                    "amount": 1_000_000 * (1.05**i),
                    "ppm": 10_000 * (1.05**i),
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


def test_investment_profit_and_buy_wealth_are_net_of_initial_cash():
    # All cash, no rent, no growth, no costs: ending wealth equals the starting cash.
    flat = pro.investment_scenario(1_000_000, 0, 100, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4.0)
    assert flat["initial_cash"] == pytest.approx(1_000_000)
    assert flat["buy_wealth"] == pytest.approx(1_000_000)
    assert flat["total_profit"] == pytest.approx(0)
    assert flat["equity_multiple"] == pytest.approx(1.0)
    assert flat["rent_wealth"] == pytest.approx(1_040_000)
    assert flat["rent_vs_buy_difference"] == pytest.approx(-40_000)

    res = pro.investment_scenario(2_500_000, 7_000, 25, 4.5, 25, 10, 2, 2, 4, 8, 6, 30_000)
    flows = res["cashflows"]
    assert res["buy_wealth"] == pytest.approx(flows["cash_flow"].sum())
    assert res["total_profit"] == pytest.approx(res["buy_wealth"] - res["initial_cash"])
    assert res["equity_multiple"] == pytest.approx(res["buy_wealth"] / res["initial_cash"])
    assert res["rent_vs_buy_difference"] == pytest.approx(res["buy_wealth"] - res["rent_wealth"])


def test_backtest_never_uses_same_day_sales():
    d = _deals(n=8, start="2024-01-01", step_days=30)
    d["date"] = pd.Timestamp("2025-06-01")  # every sale is on the same day
    d["quarter"] = pd.Timestamp("2025-04-01")
    d["deal_year"] = 2025
    bt = pro.valuation_backtest(d, "A", months=36, max_sample=8)
    assert bt["n"] == 0  # no strictly earlier comparable exists


def test_valuation_caps_subject_age_at_sixty_years():
    d = _deals(n=12, start="2023-01-01")
    d["year_built"] = 2000.0
    d["date"] = pd.Timestamp("2025-06-01")
    d["quarter"] = pd.Timestamp("2025-04-01")
    d["deal_year"] = 2025
    older = pro.valuation_comps(d, "A", 4, 90, 1960)
    ancient = pro.valuation_comps(d, "A", 4, 90, 1900)
    assert older["status"] == "ok" and ancient["status"] == "ok"
    assert older["comps"]["adj_log"].iloc[0] == pytest.approx(ancient["comps"]["adj_log"].iloc[0])


def test_quarterly_stats_single_sale_band_is_missing():
    d = _deals(n=1, start="2024-01-15")
    more = _deals(n=6, start="2024-04-01", step_days=10)
    q = pro.quarterly_stats(pd.concat([d, more], ignore_index=True), "A")
    one = q[q["deals"].eq(1)]
    assert not one.empty
    assert pd.isna(one["low"]).all() and pd.isna(one["high"]).all()
    many = q[q["deals"].gt(1)]
    assert many["low"].notna().all() and many["high"].notna().all()


def test_momentum_table_skips_current_year_even_with_high_volume():
    y = pd.Timestamp.today().year
    ly = pd.DataFrame(
        {
            "settlement_code": ["1"] * 3,
            "year": [y - 2, y - 1, y],
            "name": ["A"] * 3,
            "clean_sales": [10, 10, 20],  # current year already "above" last year
            "median_ppm_nis": [10_000.0, 11_000.0, 12_000.0],
        }
    )
    table, complete = pro.momentum_table(ly)
    assert complete == y - 1
    assert table.iloc[0]["price_change_pct"] == pytest.approx(10.0)


def test_momentum_table_excludes_zero_prior_median():
    ly = pd.DataFrame(
        {
            "settlement_code": ["1", "1", "2", "2"],
            "year": [2024, 2025, 2024, 2025],
            "name": ["A", "A", "B", "B"],
            "clean_sales": [20, 25, 15, 15],
            "median_ppm_nis": [0.0, 11_000.0, 20_000.0, 19_000.0],
        }
    )
    table, _ = pro.momentum_table(ly, today=None)
    assert set(table["town"]) == {"B"}


def test_comps_ignore_corrupt_rows():
    d = _deals(n=8)
    bad = d.iloc[[0]].copy()
    bad["amount"] = np.nan
    bad["area_sqm"] = 0.0
    r = pro.valuation_comps(pd.concat([d, bad], ignore_index=True), "A", 4, 90, 2000)
    assert r["status"] == "ok"
    assert r["n"] == 8
    assert np.isfinite(r["estimate"])


def test_watchlist_writes_strict_json_when_median_is_missing(tmp_path):
    d = _deals(n=12)
    d["ppm"] = np.nan
    items = pro.watchlist_add([], d, "A")
    assert items[0]["baseline"]["median_ppm"] is None
    path = tmp_path / "watchlist.json"
    pro.watchlist_save(items, path)
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    import json

    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_data_quality_uses_clean_table_when_given(tmp_path):
    import sqlite3

    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE deals (date TEXT, rooms REAL, year_built INTEGER, addresses TEXT, gush TEXT)"
    )
    conn.execute("INSERT INTO deals VALUES ('2025-01-01', 4, 2000, 'a', '1')")
    conn.commit()
    conn.close()
    clean = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-02-01", "2025-03-01"]),
            "rooms": [4.0, 0.0],
            "year_built": [2000.0, np.nan],
            "addresses": ["a", None],
            "gush": ["1", "2"],
            "helka": ["1", None],
        }
    )
    q = pro.data_quality(path, clean=clean)
    assert q["rows"] == 2
    assert q["first_date"] == "2025-02-01"
    assert q["missing_rooms_pct"] == 50
    assert q["missing_year_pct"] == 50
    assert q["missing_address_pct"] == 50
    assert q["missing_gush_pct"] == 50
    assert q["archive_rows"] == 1


def test_street_premium_uses_whole_town_median():
    d = _deals(n=10)
    d["addresses"] = "הרצל 5"
    cheaper = _deals(n=10, start="2024-06-01")
    cheaper["addresses"] = None  # no street, still part of the town median
    cheaper["ppm"] = cheaper["ppm"] * 0.5
    cheaper["amount"] = cheaper["amount"] * 0.5
    out = pro.street_premiums(
        pd.concat([d, cheaper], ignore_index=True), "A", months=60, min_deals=5
    )
    town_med = pd.concat([d, cheaper])["ppm"].median()
    assert out.iloc[0]["premium_pct"] == pytest.approx((d["ppm"].median() / town_med - 1) * 100)


def test_investment_scenario_break_evens_zero_year1_cash_flow():
    args = (2_500_000, 7_000, 25, 4.5, 25, 10, 2, 2, 4, 8, 6, 30_000)
    res = pro.investment_scenario(*args)
    assert res["cap_rate_pct"] == pytest.approx(res["net_yield_pct"])
    assert res["monthly_cash_flow_year1"] == pytest.approx(
        res["cashflows"].iloc[0]["cash_flow"] / 12
    )
    at_rent = pro.investment_scenario(
        args[0], res["break_even_rent_monthly"], *args[2:]
    )
    assert at_rent["monthly_cash_flow_year1"] == pytest.approx(0, abs=1)
    at_price = pro.investment_scenario(
        res["break_even_price"], args[1], *args[2:]
    )
    assert at_price["monthly_cash_flow_year1"] == pytest.approx(0, abs=1)
    # No loan and no NOI: no break-even price is invented.
    flat = pro.investment_scenario(1_000_000, 0, 100, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4.0)
    assert flat["break_even_price"] is None
