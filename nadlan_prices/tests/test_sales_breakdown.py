"""Sales breakdown: bins, missing-value rules, age buckets, minimum sample, and the tab itself."""

import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sales_breakdown as sb  # noqa: E402
from over_deals import SCHEMA  # noqa: E402


def S(*v):
    return pd.Series(list(v), dtype="float64")


# -- binning ---------------------------------------------------------------------------------


def test_size_band_edges_are_lower_inclusive():
    out = sb.size_band(S(44.9, 45, 59.9, 60, 74.9, 75, 89.9, 90, 119.9, 120, 300))
    assert out.tolist() == [
        "<45", "45-60", "45-60", "60-75", "60-75", "75-90", "75-90", "90-120", "90-120", "120+", "120+",
    ]  # fmt: skip


def test_size_band_missing_or_non_positive_is_nan():
    out = sb.size_band(S(np.nan, 0, -5))
    assert out.isna().all()


def test_rooms_zero_and_missing_are_unknown_not_a_studio():
    out = sb.room_bucket(S(0, np.nan, 0.2))
    assert out.isna().all()


def test_rooms_round_half_up_and_cap_at_6_plus():
    out = sb.room_bucket(S(1, 2.5, 3, 3.5, 5.5, 6, 7.5))
    assert out.tolist() == ["1", "3", "3", "4", "6+", "6+", "6+"]


# -- age -------------------------------------------------------------------------------------


def test_age_buckets_by_decade():
    years = S(1950, 1959, 1960, 1979, 1985, 1999, 2000, 2015, 2024)
    out = sb.age_bucket(years, S(*[2026] * 9))
    assert out.tolist() == [
        "pre-1960", "pre-1960", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s",
    ]  # fmt: skip


def test_year_after_deal_year_is_new_or_planned():
    out = sb.age_bucket(S(2025, 2026, 2027, 2035), S(2025, 2025, 2025, 2025))
    assert out.tolist() == ["2020s", sb.NEW_LABEL, sb.NEW_LABEL, sb.NEW_LABEL]


def test_missing_year_built_is_unknown_in_age_and_status():
    out = sb.age_bucket(S(0, np.nan), S(2025, 2025))
    assert out.isna().all()
    assert sb.new_status(S(0, np.nan), S(2025, 2025)).tolist() == ["unknown", "unknown"]


def test_new_vs_resale_status():
    out = sb.new_status(S(2024, 2025, 2026, 1990), S(2025, 2025, 2025, 2025))
    assert out.tolist() == ["resale", "new", "new", "resale"]


# -- prepare and select ----------------------------------------------------------------------


def raw(**over):
    base = dict(
        date=pd.Timestamp("2025-05-10"), amount=2_000_000.0, nature="דירה בבית קומות",
        area_sqm=80.0, rooms=4.0, year_built=2001, ppm=25_000.0, settlement="חיפה",
        quarter=pd.Timestamp("2025-04-01"), addresses="x 1",
    )  # fmt: skip
    base.update(over)
    return base


def frame(rows):
    return pd.DataFrame(rows)


def test_prepare_drops_impossible_rows_and_fills_missing_ppm():
    df = frame(
        [
            raw(),
            raw(area_sqm=5.0),  # not a flat
            raw(area_sqm=900.0),  # not a flat
            raw(amount=20_000.0, ppm=250.0),  # a share or family transfer
            raw(ppm=500_000.0),  # absurd price per m²
            raw(ppm=np.nan),  # recomputed from amount / area
        ]
    )
    out = sb.prepare(df)
    assert len(out) == 2
    assert out["ppm"].iloc[1] == pytest.approx(25_000.0)


def test_prepare_empty_keeps_columns():
    out = sb.prepare(frame([raw()]).iloc[0:0])
    assert {"rooms_b", "size_b", "age_b", "status"} <= set(out.columns)


def test_select_filters_town_period_status_and_slice():
    df = sb.prepare(
        frame(
            [
                raw(settlement="חיפה", year_built=2001),
                raw(settlement="חיפה", year_built=2026, rooms=3.0),
                raw(settlement="עכו", year_built=2001, date=pd.Timestamp("2024-01-02")),
            ]
        )
    )
    assert len(sb.select(df)) == 3  # no town = all Israel
    assert len(sb.select(df, towns=["חיפה"])) == 2
    assert len(sb.select(df, start=pd.Timestamp("2025-01-01"))) == 2
    assert len(sb.select(df, status="new")) == 1
    assert len(sb.select(df, status="resale")) == 2
    assert len(sb.select(df, rooms="3")) == 1
    assert len(sb.select(df, towns=["חיפה"], size="75-90", age="2000s")) == 1


# -- minimum sample --------------------------------------------------------------------------


def test_matrix_blanks_cells_below_minimum_but_keeps_counts():
    rows = [raw(ppm=20_000.0 + i) for i in range(30)] + [raw(rooms=2.0, area_sqm=50.0)] * 3
    m = sb.matrix(sb.prepare(frame(rows)), min_n=25)
    assert len(m) == 36
    big = m[(m.rooms_b == "4") & (m.size_b == "75-90")].iloc[0]
    small = m[(m.rooms_b == "2") & (m.size_b == "45-60")].iloc[0]
    assert big["enough"] and big["n"] == 30 and big["median_ppm"] == pytest.approx(20_014.5)
    assert not small["enough"] and small["n"] == 3 and np.isnan(small["median_ppm"])
    empty = m[(m.rooms_b == "6+") & (m.size_b == "<45")].iloc[0]
    assert empty["n"] == 0 and not empty["enough"]


def test_matrix_leaves_out_unknown_rooms():
    rows = [raw(rooms=0.0)] * 40 + [raw()] * 40
    m = sb.matrix(sb.prepare(frame(rows)), min_n=25)
    assert m["n"].sum() == 40


def test_minimum_sample_is_inclusive():
    g = pd.DataFrame({"n": [24, 25], "median_ppm": [1.0, 2.0], "median_amount": [1.0, 2.0]})
    out = sb.mask_small(g, 25)
    assert out["enough"].tolist() == [False, True]
    assert np.isnan(out["median_ppm"].iloc[0]) and out["median_ppm"].iloc[1] == 2.0


def test_by_age_has_every_bucket_in_order_and_skips_unknown_year():
    rows = [raw(year_built=1975)] * 30 + [raw(year_built=0)] * 30 + [raw(year_built=2030)] * 30
    g = sb.by_age(sb.prepare(frame(rows)), min_n=25)
    assert g["age_b"].tolist() == sb.AGE_LABELS
    assert g.set_index("age_b")["n"]["1970s"] == 30
    assert g.set_index("age_b")["n"][sb.NEW_LABEL] == 30
    assert g["n"].sum() == 60  # year 0 not counted


def test_quarter_mix_shares_sum_to_one():
    rows = [raw(), raw(year_built=2026), raw(quarter=pd.Timestamp("2025-07-01"))]
    m = sb.quarter_mix(sb.prepare(frame(rows)), "status")
    assert m.groupby("quarter")["share"].sum().round(6).tolist() == [1.0, 1.0]


def test_hedonic_card_missing_file_is_none(tmp_path):
    assert sb.hedonic_card(tmp_path / "nope.json") is None


# -- the tab ---------------------------------------------------------------------------------


def make_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    rng = np.random.default_rng(1)
    rows = []
    for i in range(400):
        d = date(2025, 1 + i % 12, 1 + i % 27).isoformat()
        area = float(rng.integers(45, 130))
        rows.append(
            (d, 2_000_000.0 + i * 1000, 2_000_000.0, "דירה בבית קומות", area, float(3 + i % 3),
             int(1980 + i % 50), 1.0, 25_000.0 + i, "חיפה" if i % 2 else "עכו", "4000",
             "1", str(i), "0", f"רחוב {i}")
        )  # fmt: skip
    conn.executemany("INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()


def test_tab_renders_with_filters(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    db = tmp_path / "n.sqlite"
    make_db(db)
    monkeypatch.setenv("NADLAN_DB", str(db))
    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); import sales_breakdown as s; s.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5
    at.multiselect(key="sb_towns").set_value(["חיפה"]).run()
    assert not at.exception, at.exception
    at.selectbox(key="sb_rooms").set_value("4").run()
    assert not at.exception, at.exception
    at.radio(key="sb_status").set_value("Resale").run()
    assert not at.exception, at.exception
    at.number_input(key="sb_min").set_value(500).run()  # nothing reaches the minimum: all grey
    assert not at.exception, at.exception
    at.selectbox(key="sb_period_main").set_value("Custom years").run()
    assert not at.exception, at.exception


def test_hedonic_recovers_known_effects():
    import build_hedonic as bh

    rng = np.random.default_rng(0)
    n = 6000
    area = rng.uniform(50, 130, n)
    rooms = rng.integers(2, 6, n).astype(float)
    year = rng.integers(1970, 2024, n)
    town = rng.choice(["א", "ב"], n)
    log_price = (
        11 + 0.8 * np.log(area) + 0.05 * rooms - 0.03 * (2025 - year) / 10
        + np.where(town == "א", 0.3, 0.0) + rng.normal(0, 0.02, n)
    )  # fmt: skip
    df = pd.DataFrame(
        {
            "amount": np.exp(log_price),
            "area_sqm": area,
            "rooms": rooms,
            "year_built": year,
            "deal_year": 2025,
            "settlement": town,
            "quarter": pd.Timestamp("2025-01-01"),
        }
    )
    m = bh.fit(df)
    assert m["room"] == pytest.approx(0.05, abs=0.01)
    assert m["log_area"] == pytest.approx(0.8, abs=0.03)
    assert m["premiums"][0][0] == "א"
    card = bh.card(m, "2025-12-31")
    assert card["coefficients"]["extra_room_pct"] == pytest.approx(5.1, abs=1.2)
    assert len(card["plain_language"]) == 5
