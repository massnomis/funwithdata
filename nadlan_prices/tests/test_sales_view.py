"""The app reads processed and raw-layer sales together through the `sales` view, and falls back to
`deals` alone where the raw layer has not been loaded."""

import sqlite3
from datetime import date

import deals as D
from pipeline import govmap_ingest as G


def processed_db():
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE deals (date TEXT, amount REAL, declared_amount REAL, nature TEXT, area_sqm REAL,"
        " rooms REAL, year_built INTEGER, portion_fraction REAL, price_per_sqm_normalized REAL,"
        " settlement TEXT, settlement_code TEXT, gush TEXT, helka TEXT, sub_parcel TEXT, addresses TEXT)"
    )
    conn.execute(
        "INSERT INTO deals VALUES ('2026-09-01', 2000000, 2000000, 'דירה בבית קומות', 100, 3, 2010, 1,"
        " 20000, 'חיפה', '4000', '8323', '42', '86', 'הרצל 5')"
    )
    return conn


def raw(objectid, day, amount=2_200_000, parcel=43):
    return {
        "objectid": objectid,
        "deal_date": day,
        "deal_amount": amount,
        "asset_area": 100.0,
        "rooms": 3.0,
        "property_type": "דירה",
        "deal_nature": "דירה בבית קומות",
        "settlement": "חיפה",
        "street": "הרצל",
        "house_num": 7,
        "gush": 8323,
        "parcel": parcel,
        "sub_parcel": 1,
    }


def test_falls_back_to_deals_without_the_raw_layer():
    conn = processed_db()
    assert D.sales_table(conn) == "deals"
    assert D.raw_rows(conn) == 0
    assert D.RAW_NOTE.startswith("Sales after 17 September 2026")


def test_reads_both_sources_once_the_raw_layer_is_loaded():
    conn = processed_db()
    G.ingest(conn, [raw(1, "2026-09-20")], date(2026, 9, 18), date(2026, 12, 21), "window")
    assert D.sales_table(conn) == "sales"
    assert D.raw_rows(conn) == 1
    df = D.load(conn, date(2025, 1, 1))
    assert sorted(df["date"].dt.strftime("%Y-%m-%d")) == ["2026-09-01", "2026-09-20"]


def test_newest_date_for_counts_comes_from_the_raw_rows():
    conn = processed_db()
    G.ingest(conn, [raw(2, "2026-10-03")], date(2026, 9, 18), date(2026, 12, 21), "window")
    counts, newest = D.counts_last_year(conn)
    assert newest == "2026-10-03"
    assert counts[("חיפה", "all")] == 2


def test_gap_row_matching_a_processed_sale_is_not_double_counted():
    conn = processed_db()
    res = G.ingest(
        conn,
        [raw(3, "2026-09-01", amount=2_000_000, parcel=42)],
        date(2026, 7, 1),
        date(2026, 9, 17),
        "gap",
    )
    assert res["added"] == 0  # same gush, parcel, date and amount as the processed sale
    assert len(D.load(conn, date(2025, 1, 1))) == 1
