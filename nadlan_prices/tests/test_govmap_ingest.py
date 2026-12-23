"""Raw GovMap rows: which ones are kept, how they map onto the deals columns, retirement, and the sales view."""

import sqlite3
from datetime import date

from pipeline import govmap_ingest as G

START, END = date(2026, 9, 18), date(2026, 12, 21)
GAP_START, GAP_END = date(2026, 7, 1), date(2026, 9, 17)


def row(**kw):
    base = {
        "objectid": 1,
        "deal_date": "2026-09-20",
        "deal_amount": 2_000_000,
        "asset_area": 100.0,
        "rooms": 3.0,
        "property_type": "דירה",
        "deal_nature": "דירה בבית קומות",
        "settlement": "חיפה",
        "street": "הרצל",
        "house_num": 5,
        "gush": 8323,
        "parcel": 42,
        "sub_parcel": 86,
    }
    base.update(kw)
    return base


def db(processed_rows=()):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE deals (date TEXT, amount REAL, declared_amount REAL, nature TEXT, area_sqm REAL,"
        " rooms REAL, year_built INTEGER, portion_fraction REAL, price_per_sqm_normalized REAL,"
        " settlement TEXT, settlement_code TEXT, gush TEXT, helka TEXT, sub_parcel TEXT, addresses TEXT)"
    )
    conn.execute(
        "INSERT INTO deals (date, amount, settlement, settlement_code) VALUES ('2026-09-01', 1, 'חיפה', '4000')"
    )
    for date_, amount, gush, helka in processed_rows:
        conn.execute(
            "INSERT INTO deals (date, amount, settlement, settlement_code, gush, helka) "
            "VALUES (?, ?, 'חיפה', '4000', ?, ?)",
            (date_, amount, gush, helka),
        )
    return conn


def test_keeps_a_clean_apartment_and_maps_columns():
    conn = db()
    res = G.ingest(conn, [row()], START, END, "window")
    assert res["added"] == 1 and res["dropped"] == {}
    got = conn.execute(
        "SELECT date, amount, declared_amount, nature, area_sqm, rooms, year_built, portion_fraction,"
        " price_per_sqm_normalized, settlement, settlement_code, gush, helka, sub_parcel, addresses,"
        " objectid, source FROM govmap_deals"
    ).fetchone()
    assert got == (
        "2026-09-20",
        2_000_000,
        2_000_000,
        "דירה בבית קומות",
        100.0,
        3.0,
        None,
        1.0,
        20_000.0,
        "חיפה",
        "4000",
        "8323",
        "42",
        "86",
        "הרצל 5",
        1,
        "window",
    )


def test_each_rule_drops_with_its_reason():
    cases = {
        "not an apartment": row(objectid=2, property_type="משרד"),
        "outside the window": row(objectid=3, deal_date="2026-09-10"),
        "no settlement name": row(objectid=4, settlement=None),
        "amount or area outside the rules": row(objectid=5, deal_amount=5_000),
        "price per m2 outside the rules": row(objectid=6, asset_area=10.0, deal_amount=50_000_000),
    }
    for reason, r in cases.items():
        kept, dropped = G.select([r], START, END)
        assert kept == [], reason
        assert dropped == {reason: 1}, reason


def test_repeated_objectid_is_dropped_once():
    kept, dropped = G.select([row(objectid=7), row(objectid=7)], START, END)
    assert len(kept) == 1 and dropped == {"repeated row": 1}


def test_rerun_replaces_instead_of_doubling():
    conn = db()
    G.ingest(conn, [row()], START, END, "window")
    G.ingest(conn, [row()], START, END, "window")
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 1


def test_window_rows_are_retired_once_the_processed_feed_reaches_their_date():
    conn = db()
    G.ingest(conn, [row(objectid=8, deal_date="2026-09-20")], START, END, "window")
    conn.execute("INSERT INTO deals (date, amount, settlement) VALUES ('2026-09-25', 1, 'חיפה')")
    res = G.ingest(conn, [], START, END, "window")
    assert res["retired"]["window"] == 1
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 0


def test_gap_row_with_a_processed_counterpart_is_left_out():
    conn = db(processed_rows=[("2026-08-10", 2_000_000, "8323", "42")])
    res = G.ingest(conn, [row(objectid=10, deal_date="2026-08-10")], GAP_START, GAP_END, "gap")
    assert res["added"] == 0 and res["already_in_processed"] == 1


def test_gap_row_without_counterpart_is_added_and_retired_when_one_appears():
    conn = db()
    res = G.ingest(conn, [row(objectid=11, deal_date="2026-08-10")], GAP_START, GAP_END, "gap")
    assert res["added"] == 1
    # the processed feed now holds the same sale: the gap row goes
    conn.execute(
        "INSERT INTO deals (date, amount, settlement, settlement_code, gush, helka) "
        "VALUES ('2026-08-10', 2000000, 'חיפה', '4000', '8323', '42')"
    )
    res = G.ingest(conn, [], GAP_START, GAP_END, "gap")
    assert res["retired"]["gap"] == 1
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 0


def test_gap_rows_survive_a_window_run_and_vice_versa():
    conn = db()
    G.ingest(conn, [row(objectid=12, deal_date="2026-08-10")], GAP_START, GAP_END, "gap")
    G.ingest(conn, [row(objectid=13, deal_date="2026-09-20")], START, END, "window")
    G.ingest(conn, [], START, END, "window")
    sources = sorted(r[0] for r in conn.execute("SELECT source FROM govmap_deals"))
    assert sources == ["gap", "window"]


def test_settlement_without_processed_match_has_null_code():
    conn = db()
    res = G.ingest(conn, [row(objectid=9, settlement="שם חדש")], START, END, "window")
    assert res["without_code"] == 1
    assert conn.execute("SELECT settlement_code FROM govmap_deals").fetchone()[0] is None


def test_sales_view_unions_processed_and_raw_with_matching_columns():
    conn = db()
    G.ingest(conn, [row()], START, END, "window")
    n = conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    assert n == 2
    assert conn.execute("SELECT MAX(date) FROM sales").fetchone()[0] == "2026-09-20"
