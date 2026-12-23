import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import Store


def _store(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    st._db.executemany(
        "INSERT INTO places (kind, id, name, settlement_id, settlement_name, lat, lon) "
        "VALUES (?,?,?,?,?,?,?)",
        [
            ("neighborhood", 1, "Recent", 10, "Town", 32.0, 34.0),
            ("neighborhood", 2, "Old", 10, "Town", 32.0, 34.0),
            ("neighborhood", 3, "Never", 10, "Town", 32.0, 34.0),
        ],
    )
    st._db.executemany(
        "INSERT INTO summary (kind, id, market, rooms, last_year_avg, change_pct) "
        "VALUES (?,?,?,?,?,?)",
        [
            ("neighborhood", 1, "buy", "4", 2_000_000.0, 3.0),
            (
                "neighborhood",
                2,
                "buy",
                "4",
                None,
                0.0,
            ),  # the source sometimes says 0.0 with no sales
            ("neighborhood", 3, "buy", "4", None, None),
        ],
    )
    st._db.executemany(
        "INSERT INTO series (kind, id, market, rooms, year, month, price, country_price) "
        "VALUES (?,?,?,?,?,?,?,?)",
        [
            ("neighborhood", 1, "buy", "4", 2026, 3, 1_500_000.0, 1_600_000.0),
            ("neighborhood", 2, "buy", "4", 2025, 3, 1_900_000.0, 1_600_000.0),
            ("neighborhood", 2, "buy", "4", 2026, 3, 2_100_000.0, 1_650_000.0),
            (
                "neighborhood",
                2,
                "buy",
                "4",
                2026,
                6,
                None,
                1_700_000.0,
            ),  # newest month has no price
            ("neighborhood", 2, "buy", "3", 2026, 3, 999.0, 1_000_000.0),  # other room count
            ("neighborhood", 3, "buy", "4", 2026, 6, None, 1_700_000.0),
        ],
    )
    st._db.commit()
    return st


def _row(df, name):
    return df[df["name"] == name].iloc[0]


def test_headline_price_is_kept_when_there_is_a_recent_sale(tmp_path):
    df = _store(tmp_path).places_table("neighborhood", "buy", "4")
    r = _row(df, "Recent")
    assert r["price"] == 2_000_000
    assert pd.isna(r["price_as_of"])


def test_last_known_price_is_the_newest_month_with_a_price(tmp_path):
    df = _store(tmp_path).places_table("neighborhood", "buy", "4")
    r = _row(df, "Old")
    assert r["price"] == 2_100_000  # 2026-03, not the empty 2026-06 month
    assert r["price_as_of"] == "2026-03"
    assert pd.isna(r["change_pct"])  # change is not filled in from the series


def test_no_figures_anywhere_stays_empty(tmp_path):
    df = _store(tmp_path).places_table("neighborhood", "buy", "4")
    r = _row(df, "Never")
    assert pd.isna(r["price"])
    assert pd.isna(r["price_as_of"])


def test_last_known_price_is_per_room_count(tmp_path):
    df = _store(tmp_path).places_table("neighborhood", "buy", "3")
    r = _row(df, "Old")
    assert r["price"] == 999
    assert r["price_as_of"] == "2026-03"
