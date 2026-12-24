import json
import sqlite3
from datetime import date

import over_deals
import pytest
from pipeline import govmap_ingest as G
from pipeline import govmap_refresh as R


def _raw(objectid, day, amount=2_000_000):
    return {
        "objectid": objectid,
        "deal_date": day,
        "deal_amount": amount,
        "asset_area": 80,
        "rooms": 3,
        "property_type": "דירה",
        "deal_nature": "דירה בבית קומות",
        "settlement": "חיפה",
        "street": "הרצל",
        "house_num": 1,
        "gush": 1,
        "parcel": 2,
        "sub_parcel": 3,
    }


def _db(newest):
    conn = sqlite3.connect(":memory:")
    over_deals.ensure_schema(conn)
    G.ensure_schema(conn)
    if newest:
        conn.execute(
            "INSERT INTO deals (date, amount, gush, helka) VALUES (?, 2000000, '1', '2')", (newest,)
        )
        conn.commit()
    return conn


def _fetch(rows, asked):
    def fetch(start, end, out):
        asked.append((start, end))
        out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    return fetch


def test_starts_after_the_newest_processed_sale():
    conn, asked = _db("2026-09-17"), []
    R.refresh(conn, date(2026, 10, 9), _fetch([_raw(1, "2026-10-08")], asked))
    assert asked == [(date(2026, 9, 18), date(2026, 10, 9))]
    assert conn.execute("SELECT MAX(date) FROM sales").fetchone()[0] == "2026-10-08"


def test_running_twice_adds_nothing():
    conn = _db("2026-09-17")
    for _ in range(2):
        R.refresh(conn, date(2026, 10, 9), _fetch([_raw(1, "2026-10-08")], []))
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 1


def test_raw_sale_goes_when_the_processed_feed_reaches_it():
    conn = _db("2026-09-17")
    R.refresh(conn, date(2026, 10, 9), _fetch([_raw(1, "2026-10-08")], []))
    conn.execute("INSERT INTO deals (date, amount, gush, helka) VALUES ('2026-10-08', 2000000, '1', '2')")
    R.refresh(conn, date(2026, 10, 9), _fetch([], []))
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 0


def test_empty_deals_table_is_an_error():
    with pytest.raises(RuntimeError):
        R.refresh(_db(None), date(2026, 10, 9), _fetch([], []))
