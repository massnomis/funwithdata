"""Long-run deal history: the quarterly town series (build_series_history) and the archive hedonic."""

from __future__ import annotations

import sqlite3

import build_hedonic as bh
import build_series_history as B
import db as nadlan_db
import deals as dealmod
import over_deals
import pandas as pd
import pytest
import sales_breakdown as sb

INSERT_DEAL = """INSERT INTO deals (date, amount, declared_amount, nature, area_sqm, rooms,
    year_built, portion_fraction, price_per_sqm_normalized, settlement, settlement_code)
    VALUES (?,?,?,?,?,?,?,?,?,?,?)"""


def _deal(conn, date, amount, code="4000", settlement="חיפה", rooms=3, area=80.0, yb=1990):
    conn.execute(
        INSERT_DEAL,
        (
            date,
            amount,
            amount,
            "דירה בבית קומות",
            area,
            rooms,
            yb,
            1.0,
            amount / area,
            settlement,
            code,
        ),
    )


def _empty(tmp_path):
    conn = sqlite3.connect(tmp_path / "t.sqlite")
    conn.executescript(nadlan_db.SCHEMA + over_deals.SCHEMA)
    return conn


def test_series_history_builder_writes_quarterly_medians(tmp_path):
    conn = _empty(tmp_path)
    for i in range(12):  # Q1 2000, town 4000, 3 rooms
        _deal(conn, f"2000-0{1 + i % 3}-10", 1_000_000 + 1000 * i)
    for i in range(12):  # Q2 2000
        _deal(conn, "2000-06-10", 1_100_000 + 1000 * i)
    for i in range(3):  # Q3 2001, too few deals for a town-quarter: must not be written
        _deal(conn, "2001-08-05", 900_000 + 1000 * i, code="5000", settlement="קריות")
    for i in range(12):  # 1 room: "all" only, not "3"
        _deal(conn, "2002-02-05", 700_000 + 1000 * i, rooms=1)
    conn.commit()

    n = B.build(conn)
    rows = conn.execute(
        "SELECT id, rooms, year, month, price, country_price, deals FROM series_history "
        "ORDER BY id, rooms, year, month"
    ).fetchall()
    assert n == len(rows)
    ids = {r[0] for r in rows}
    assert 5000 not in ids  # below MIN_DEALS: nothing written
    got = {(r[0], r[1], r[2], r[3]): (r[4], r[5], r[6]) for r in rows}
    # 2000 Q1: median of 1,000,000 + 0..11k = 1,005,500
    assert got[(4000, "all", 2000, 3)][0] == pytest.approx(1_005_500)
    assert got[(4000, "all", 2000, 3)][2] == 12
    assert got[(4000, "3", 2000, 6)][0] == pytest.approx(1_105_500)
    assert (4000, "4", 2000, 3) not in got  # no 4-room deals
    assert (4000, "all", 2002, 3) in got and (4000, "3", 2002, 3) not in got
    assert all(r[5] is not None for r in rows)  # country line is filled in
    # months encode quarter ends like the published series
    assert {r[3] for r in rows} <= {3, 6, 9, 12}
    # running it again replaces, not duplicates
    B.build(conn)
    assert conn.execute("SELECT COUNT(*) FROM series_history").fetchone()[0] == len(rows)


def test_splice_scales_to_published_level():
    ours = pd.DataFrame(
        {
            "id": [1, 1],
            "rooms": ["all", "all"],
            "year": [2000, 2000],
            "month": [3, 6],
            "price": [1000.0, 2000.0],
            "deals": [50, 50],
        }
    )
    nat = pd.DataFrame(
        {"rooms": ["all", "all"], "year": [2000, 2000], "month": [3, 6], "price": [1000.0, 2000.0]}
    )
    published = pd.DataFrame(
        {
            "id": [1, 1],
            "rooms": ["all", "all"],
            "year": [2000, 2000],
            "month": [3, 6],
            "price": [900.0, 1800.0],
            "country_price": [950.0, 1900.0],
        }
    )
    out = B.splice(ours, nat, published).sort_values("month")
    assert out["price"].tolist() == [900.0, 1800.0]  # factor 0.9
    assert out["country_price"].tolist() == [950.0, 1900.0]  # national factor 0.95


def test_splice_leaves_towns_without_a_published_series_alone():
    ours = pd.DataFrame(
        {
            "id": [9],
            "rooms": ["all"],
            "year": [2000],
            "month": [3],
            "price": [1000.0],
            "deals": [20],
        }
    )
    nat = pd.DataFrame({"rooms": ["all"], "year": [2000], "month": [3], "price": [1000.0]})
    published = pd.DataFrame(
        {
            "id": [1],
            "rooms": ["all"],
            "year": [2000],
            "month": [3],
            "price": [900.0],
            "country_price": [950.0],
        }
    )
    out = B.splice(ours, nat, published)
    assert out.loc[0, "price"] == 1000.0
    assert out.loc[0, "country_price"] == 950.0


def test_store_series_table_unions_published_and_history(tmp_path):
    st = nadlan_db.Store(tmp_path / "t.sqlite")
    with st._db:
        st._db.executemany(
            "INSERT INTO series VALUES (?,?,?,?,?,?,?,?)",
            [
                ("settlement", 5000, "buy", "3", 2021, 3, 2100000.0, 1600000.0),
                ("settlement", 5000, "buy", "3", 2021, 6, 2200000.0, 1650000.0),
            ],
        )
        st._db.executemany(
            "INSERT INTO series_history VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    "settlement",
                    5000,
                    "buy",
                    "3",
                    2020,
                    12,
                    1900000.0,
                    1500000.0,
                    30,
                ),  # ours, before
                ("settlement", 5000, "buy", "3", 2021, 3, 1999999.0, 1.0, 30),  # published wins
                ("settlement", 5000, "buy", "3", 2021, 6, 1999999.0, 1.0, 30),
                ("settlement", 5000, "buy", "3", 2026, 9, 2500000.0, 1900000.0, 40),  # ours, after
            ],
        )
    s = st.series_table("settlement", 5000, "buy", "3")
    assert [(r.year, r.month) for r in s.itertuples()] == [
        (2020, 12),
        (2021, 3),
        (2021, 6),
        (2026, 9),
    ]
    assert s["price"].tolist() == [1900000.0, 2100000.0, 2200000.0, 2500000.0]
    assert s["date"].iloc[0] == pd.Timestamp("2020-12-01")
    st.close()


def test_store_series_table_without_history_table(tmp_path):
    """A database where build_series_history.py never ran still returns the published series."""
    st = nadlan_db.Store(tmp_path / "old.sqlite")
    with st._db:
        st._db.execute("INSERT INTO series VALUES ('settlement',1,'buy','all',2021,3,1.0,1.0)")
        st._db.execute("DROP TABLE series_history")
    s = st.series_table("settlement", 1, "buy", "all")
    assert len(s) == 1 and s.loc[0, "price"] == 1.0
    st.close()


def test_fit_history_matches_fit_on_the_same_deals(tmp_path):
    conn = _empty(tmp_path)
    for i in range(1500):
        city = "א" if i % 2 else "ב"
        code = "4000" if city == "א" else "4001"
        year = 2000 + i % 3
        _deal(
            conn,
            f"{year}-{(i % 12) + 1:02d}-15",
            900_000 + 60_000 * (i % 7) + (300_000 if city == "א" else 0),
            code=code,
            settlement=city,
            rooms=3 + ((i // 5) % 3),
            area=70 + i % 30,
        )
        conn.execute(
            "UPDATE deals SET year_built = ? WHERE rowid = last_insert_rowid()",
            (1950 + (i * 7) % 70,),
        )
    conn.commit()
    prepared = sb.prepare(dealmod.apartments(dealmod.load(conn, pd.Timestamp("1998-01-01").date())))
    direct = bh.fit(prepared)
    chunked = bh.fit_history(conn, pd.Timestamp("1998-01-01").date())
    assert chunked["n"] == direct["n"]
    assert chunked["r2"] == pytest.approx(direct["r2"], abs=1e-6)
    for key in ("log_area", "room", "per_decade", "new", "median_area"):
        assert chunked[key] == pytest.approx(direct[key], rel=1e-6)
    assert [t[0] for t in chunked["premiums"]] == [t[0] for t in direct["premiums"]]
