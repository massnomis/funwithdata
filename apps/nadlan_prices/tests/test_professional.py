"""Tests for the professional upgrade modules (quality, macro, analytics, portfolio, workspace)."""

from __future__ import annotations

import analytics
import macro
import numpy as np
import pandas as pd
import portfolio
import pytest
import quality
import workspace


@pytest.fixture()
def deals() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    # Eight towns x 24 months: enough for trust, activity and fair-value tables.
    towns = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta")
    for t_i, town in enumerate(towns):
        base_ppm = 20_000.0 + 2_000.0 * t_i
        for i in range(60):
            month = i % 24
            date = pd.Timestamp(2025, 1, 1) + pd.DateOffset(months=month)
            area = float(rng.choice([70, 90, 110]))
            ppm = base_ppm * (1 + 0.01 * month / 12) * (1 + rng.normal(0, 0.05))
            rows.append(
                {
                    "date": date,
                    "settlement": town,
                    "ppm": ppm,
                    "amount": ppm * area,
                    "area_sqm": area,
                    "rooms": float(rng.choice([3, 4, 5])),
                    "year_built": int(rng.choice([1975, 1990, 2005, 2020])),
                    "addresses": f"Street {i % 10} {i % 50 + 1}",
                    "status": "new" if i % 5 == 0 else "resale",
                }
            )
    return pd.DataFrame(rows)


def test_quality_partial_quarter_and_trust(deals):
    assert quality.partial_quarter(deals) is True  # newest date is not quarter end
    complete = pd.DataFrame({"date": pd.to_datetime(["2026-09-30"])})
    assert quality.partial_quarter(complete) is False

    t = quality.town_trust(deals, "Alpha")
    assert t["status"] == "ok"
    assert t["n_12m"] > 20
    assert t["grade"] in quality.DEAL_GRADES
    assert 0 <= t["missing_year_pct"] <= 100
    assert t["partial_quarter"] is True

    table = quality.quality_table(deals)
    assert "Alpha" in set(table["settlement"]) and "Beta" in set(table["settlement"])
    assert table["n_12m"].gt(0).all()
    assert table["grade"].notna().all()


def test_quality_activity_and_governance(deals):
    act = quality.activity_summary(deals, "Alpha")
    assert not act.empty
    assert {"quarter", "deals", "median_ppm", "new_share_pct"}.issubset(act.columns)
    stats = quality.activity_stats(deals, "Alpha")
    assert stats["deals_12m"] > 0
    assert "Listings" in stats["proxy_note"]
    anomalies = quality.anomaly_summary(deals)
    assert anomalies["rows"] == len(deals)
    assert anomalies["suspect_duplicates"] == 0
    manifest = quality.manifest(deals, {"n_deals": 100, "r2": 0.8}, cpi_rows=10)
    assert manifest["manifest_version"]
    assert manifest["datasets"][0]["rows"] == len(deals)
    assert manifest["anomalies"]["rows"] == len(deals)


def test_macro_snapshot_and_real_terms():
    cpi = macro.load_cpi()
    assert len(cpi) > 300
    assert cpi["date"].is_monotonic_increasing
    assert cpi["value"].iloc[-1] == pytest.approx(105.0, abs=0.6)

    toy = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-15", "2025-06-10"]), "price": [1000.0, 1000.0]}
    )
    toy_cpi = pd.DataFrame(
        {"date": pd.to_datetime(["2020-01-01", "2025-06-01"]), "value": [80.0, 100.0]}
    )
    real = macro.real_terms(toy, "price", "date", cpi=toy_cpi)
    assert real["real_price"].iloc[1] == pytest.approx(1000.0)
    assert real["real_price"].iloc[0] == pytest.approx(1250.0)
    assert macro.cpi_at(toy_cpi, "2024-01-01") == pytest.approx(80.0)


def test_analytics_seasonality_and_mix_index(deals):
    q = pd.DataFrame(
        {
            "quarter": pd.date_range("2020-01-01", periods=12, freq="QS"),
            "median_ppm": [100, 101, 102, 120, 103, 104, 105, 124, 106, 107, 108, 128],
        }
    )
    adjusted = analytics.seasonal_adjust(q)
    assert "seasonal_factor" in adjusted
    # Q4 should carry a positive seasonal factor and be divided down.
    q4 = adjusted[adjusted["quarter"].dt.quarter.eq(4)]
    assert (q4["seasonal_factor"] > 1).all()
    assert (q4["seasonal_value"] < q4["median_ppm"]).all()

    idx = analytics.mix_adjusted_index(deals, "Alpha", min_deals=20, min_per_quarter=3)
    assert idx is not None
    assert len(idx["index"]) >= 2
    assert idx["index"]["index"].iloc[0] == pytest.approx(1.0)
    assert idx["index"]["index"].notna().all()


def test_analytics_address_history(deals):
    hist = analytics.address_history(deals, "Alpha", "Street 1")
    assert not hist.empty
    assert hist["addresses"].str.contains("Street 1").all()
    assert analytics.address_history(deals, "Alpha", "").empty
    assert analytics.address_history(deals, "Alpha", "No Such Street").empty


def test_analytics_drivers_fair_value_and_basket(deals):
    hed = {
        "coefficients": {
            "area_elasticity": 0.74,
            "extra_room_pct": 4.3,
            "per_decade_older_pct": -4.1,
            "new_or_planned_pct": -3.9,
        }
    }
    d = analytics.driver_decomposition(
        hed, area=120, rooms=5, year_built=1990, deal_year=2026, town_premium_pct=50
    )
    assert len(d["factors"]) == 5
    assert d["total_premium_pct"] != 0
    assert any(
        f["factor"] == "Town premium" and f["effect_pct"] == pytest.approx(50.0)
        for f in d["factors"]
    )

    fv = analytics.fair_value_table(deals, min_sales=20, months=36)
    assert {"Alpha", "Beta"}.issubset(set(fv["town"]))
    assert {"expected_ppm", "gap_pct"}.issubset(fv.columns)
    assert fv["gap_pct"].notna().all()

    basket = analytics.comparison_basket(deals, ["Alpha", "Beta"], min_per_quarter=5)
    assert not basket.empty
    for col in basket.columns:
        first = basket[col].first_valid_index()
        assert basket.at[first, col] == pytest.approx(100.0)


def test_portfolio_metrics_stress_and_concentration():
    props = [
        {
            "town": "Alpha",
            "value": 2_000_000,
            "loan": 1_000_000,
            "monthly_rent": 6_000,
            "annual_opex": 12_000,
            "rate_pct": 4.5,
            "term_years": 25,
        },
        {
            "town": "Beta",
            "value": 3_000_000,
            "loan": 1_500_000,
            "monthly_rent": 10_000,
            "annual_opex": 18_000,
            "rate_pct": 4.5,
            "term_years": 25,
        },
    ]
    m = portfolio.portfolio_metrics(props)
    assert m["n"] == 2
    assert m["total_value"] == pytest.approx(5_000_000)
    assert m["ltv_pct"] == pytest.approx(50.0)
    assert m["dscr"] > 0
    assert m["top_town_share_pct"] == pytest.approx(60.0)

    stress = portfolio.portfolio_stress(props, price_shocks=(-20, 0), rate_shocks=(0, 2))
    assert len(stress) == 4
    worst = stress[(stress["price_shock_pct"] == -20) & (stress["rate_shock_pct"] == 2)].iloc[0]
    assert worst["ltv_pct"] > m["ltv_pct"]
    assert worst["dscr"] < m["dscr"]

    conc = portfolio.concentration(props)
    assert conc["value_share_pct"].sum() == pytest.approx(100.0)


def test_workspace_roundtrip_and_validation():
    ws = workspace.empty_workspace()
    ws = workspace.add_view(ws, "TA price watch", {"town": "Alpha", "threshold": 5})
    ws = workspace.add_note(ws, "Alpha", "Check street premiums", author="Sam")
    assert len(ws["views"]) == 1 and len(ws["notes"]) == 1
    ws = workspace.add_view(ws, "TA price watch", {"town": "Beta"})
    assert len(ws["views"]) == 1 and ws["views"][0]["payload"]["town"] == "Beta"
    payload = workspace.export_bytes(ws)
    again = workspace.import_bytes(payload)
    assert again["views"][0]["name"] == "TA price watch"
    assert again["notes"][0]["text"] == "Check street premiums"
    ws = workspace.remove_note(ws, 0)
    assert ws["notes"] == []
    ws = workspace.remove_view(ws, "TA price watch")
    assert ws["views"] == []
    with pytest.raises(ValueError):
        workspace.import_bytes(b"not json")
    with pytest.raises(ValueError):
        workspace.import_bytes(b"{}")
    with pytest.raises(ValueError):
        workspace.add_view(ws, "   ")


def test_the_table_and_the_badge_give_a_town_the_same_grade(deals):
    table = quality.quality_table(deals).set_index("settlement")
    for town in deals["settlement"].unique():
        badge = quality.town_trust(deals, town)
        for key in ("grade", "n_12m", "outlier_pct", "missing_year_pct", "median_ppm"):
            assert table.at[town, key] == badge[key], (town, key)


def build_db(path) -> None:
    """A small deal database in the real layout: eight towns, 220 sales each since 2023."""
    from db import Store
    from over_deals import SCHEMA

    rng = np.random.default_rng(3)
    towns = ["תל אביב -יפו", "חיפה", "ירושלים", "רחובות", "אשדוד", "נתניה", "חולון", "בת ים"]
    rows = []
    for k, town in enumerate(towns):
        for i in range(220):
            day = pd.Timestamp(2023, 1, 5) + pd.DateOffset(days=i * 6)
            area = float(rng.choice([60, 80, 100, 120]))
            ppm = float((18_000 + 3_000 * k) * (1 + 0.0004 * i) * (1 + rng.normal(0, 0.06)))
            rooms, built = (
                float(rng.choice([2, 3, 4, 5])),
                int(rng.choice([1965, 1985, 2005, 2023])),
            )
            rows.append(
                (day.date().isoformat(), ppm * area, ppm * area, "דירה בבית קומות", area, rooms)
                + (built, 1.0, ppm, town, str(5000 + k), str(100 + i % 30), str(i % 50), "000")
                + (f"הרצל {i % 40 + 1}",)
            )
    store = Store(path)
    store._db.executescript(SCHEMA)
    store._db.executemany(f"INSERT INTO deals VALUES ({','.join('?' * 15)})", rows)
    store._db.commit()
    store.close()


@pytest.fixture()
def pro_page(tmp_path, monkeypatch):
    """Opens the Pro page as a new visitor each time it is called."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    build_db(tmp_path / "t.sqlite")
    monkeypatch.setenv("NADLAN_DB", str(tmp_path / "t.sqlite"))
    st.cache_data.clear()
    here = str(Path(__file__).resolve().parents[1])
    script = f"import sys; sys.path.insert(0, {here!r})\nimport pro\npro.render()\n"
    return lambda: AppTest.from_string(script, default_timeout=120).run()


def test_every_pro_tab_renders_with_the_new_controls(pro_page):
    at = pro_page()
    assert not at.exception
    assert [t.label for t in at.tabs][:8] == [
        "Valuation & comps",
        "Indices & momentum",
        "Investment",
        "Portfolio & credit",
        "Risk & micro-location",
        "Watchlist",
        "Saved views & notes",
        "Trust & data",
    ]
    at.checkbox(key="pro_idx_real").check()
    at.checkbox(key="pro_idx_seasonal").check().run()
    assert not at.exception
    at.text_input(key="pro_val_address").set_value("הרצל 1").run()
    assert not at.exception
    assert any("Address history" in m.value for m in at.markdown)
    at.button(key="pro_pf_add").click().run()
    assert not at.exception
    assert any(m.label == "Portfolio value" for m in at.metric)


def test_notes_stay_with_the_visitor_and_are_not_written_to_disk(pro_page, tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "DEFAULT_PATH", tmp_path / "ws.json")
    assert workspace.SHARED is False
    mine = pro_page()
    mine.text_area(key="pro_ws_text").set_value("private note").run()
    mine.button(key="pro_ws_note_btn").click().run()
    assert not mine.exception
    assert mine.session_state["pro_workspace"]["notes"][0]["text"] == "private note"
    assert "pro_workspace" not in pro_page().session_state  # another visitor
    assert not workspace.DEFAULT_PATH.exists()
