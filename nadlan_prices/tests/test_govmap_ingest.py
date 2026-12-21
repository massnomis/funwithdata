"""Raw GovMap rows: which ones are kept, how they map onto the deals columns, and retirement."""

import sqlite3
from datetime import date

from pipeline import govmap_ingest as G

START, END = date(2026, 9, 18), date(2026, 12, 21)


def row(**kw):
    base = {
        "objectid": 1, "deal_date": "2026-09-20", "deal_amount": 2_000_000, "asset_area": 100.0,
        "rooms": 3.0, "property_type": "דירה", "deal_nature": "דירה בבית קומות",
        "settlement": "חיפה", "street": "הרצל", "house_num": 5, "gush": 8323, "parcel": 42,
        "sub_parcel": 86,
    }
    base.update(kw)
    return base


def db():
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE deals (date TEXT, amount REAL, declared_amount REAL, nature TEXT, area_sqm REAL,"
        " rooms REAL, year_built INTEGER, portion_fraction REAL, price_per_sqm_normalized REAL,"
        " settlement TEXT, settlement_code TEXT, gush TEXT, helka TEXT, sub_parcel TEXT, addresses TEXT)"
    )
    conn.execute(
        "INSERT INTO deals (date, amount, settlement, settlement_code) VALUES ('2026-09-01', 1, 'חיפה', '4000')"
    )
    return conn


def test_keeps_a_clean_apartment_and_maps_columns():
    conn = db()
    res = G.ingest(conn, [row()], START, END)
    assert res["kept"] == 1 and res["dropped"] == {}
    got = conn.execute(
        "SELECT date, amount, declared_amount, nature, area_sqm, rooms, year_built, portion_fraction,"
        " price_per_sqm_normalized, settlement, settlement_code, gush, helka, sub_parcel, addresses,"
        " objectid FROM govmap_deals"
    ).fetchone()
    assert got == (
        "2026-09-20", 2_000_000, 2_000_000, "דירה בבית קומות", 100.0, 3.0, None, 1.0, 20_000.0,
        "חיפה", "4000", "8323", "42", "86", "הרצל 5", 1,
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
    G.ingest(conn, [row()], START, END)
    G.ingest(conn, [row()], START, END)
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 1


def test_rows_on_or_before_the_processed_feed_are_retired():
    conn = db()
    G.ingest(conn, [row(objectid=8, deal_date="2026-09-20")], START, END)
    # the processed feed now holds a date on or after the raw row: the raw row goes
    conn.execute("INSERT INTO deals (date, amount, settlement) VALUES ('2026-09-25', 1, 'חיפה')")
    res = G.ingest(conn, [], START, END)
    assert res["retired_as_processed"] == 1
    assert conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0] == 0


def test_settlement_without_processed_match_has_null_code():
    conn = db()
    res = G.ingest(conn, [row(objectid=9, settlement="שם חדש")], START, END)
    assert res["without_code"] == 1
    assert conn.execute("SELECT settlement_code FROM govmap_deals").fetchone()[0] is None


def test_union_with_processed_has_matching_columns():
    conn = db()
    G.ingest(conn, [row()], START, END)
    n = conn.execute(
        "SELECT COUNT(*) FROM (SELECT date, amount, settlement FROM deals UNION ALL "
        "SELECT date, amount, settlement FROM govmap_deals)"
    ).fetchone()[0]
    assert n == 2
