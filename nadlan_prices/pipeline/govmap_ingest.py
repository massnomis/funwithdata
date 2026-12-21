"""Load GovMap window rows into their own table, govmap_deals, beside the processed deals.

    python -m pipeline.govmap_ingest data/govmap_window.jsonl nadlan_prices_db --from 2026-09-18 --to 2026-12-21

The rows come from pipeline.govmap_window (the Tax Authority's raw deal layer, via over.org.il).
They are kept apart from `deals`, the processed feed, so the nightly over_deals.py refresh never
touches them. Their columns match `deals` in name and order, plus `objectid`, so a query can
read both tables with UNION ALL.

What the raw layer does not give, and how it is filled:
- portion_fraction: always 1.0. A partly sold property is treated as fully sold, so its price
  per m² is understated. This is the main caveat.
- year_built: NULL.
- settlement_code: the code the processed feed uses for the same settlement name. Names with
  no processed match keep a NULL code and are left out of settlement-level figures.

Filters follow pipeline/clean.py (amount at least 10,000; area 10-1,000 m²; price per m²
1,000-200,000) and deals.apartments (a dwelling nature). Rows dated outside the window, rows
without a settlement name, and repeated objectids are dropped and counted by reason.

Once the processed feed holds a date, its raw rows are retired: the processed rows win.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from datetime import date
from pathlib import Path

DEALS_COLUMNS = (
    "date, amount, declared_amount, nature, area_sqm, rooms, year_built, portion_fraction,"
    " price_per_sqm_normalized, settlement, settlement_code, gush, helka, sub_parcel, addresses"
)
TABLE = """
CREATE TABLE IF NOT EXISTS govmap_deals (
    date TEXT NOT NULL, amount REAL, declared_amount REAL, nature TEXT, area_sqm REAL, rooms REAL,
    year_built INTEGER, portion_fraction REAL, price_per_sqm_normalized REAL,
    settlement TEXT, settlement_code TEXT, gush TEXT, helka TEXT, sub_parcel TEXT, addresses TEXT,
    objectid INTEGER PRIMARY KEY
)
"""
INDEX = "CREATE INDEX IF NOT EXISTS govmap_deals_date ON govmap_deals(date)"
DWELLING_NATURE = ("דירה", "קוטג")  # same test as deals.apartments


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(TABLE)
    conn.execute(INDEX)


def settlement_codes(conn: sqlite3.Connection) -> dict[str, str]:
    """The settlement code the processed feed uses for each name (its most common)."""
    best: dict[str, tuple[str, int]] = {}
    for name, code, n in conn.execute(
        "SELECT settlement, settlement_code, COUNT(*) FROM deals "
        "WHERE settlement IS NOT NULL AND settlement_code IS NOT NULL GROUP BY 1, 2"
    ):
        if name not in best or n > best[name][1]:
            best[name] = (code, n)
    return {name: code for name, (code, _) in best.items()}


def to_row(r: dict, codes: dict[str, str]) -> tuple:
    amount, area = float(r["deal_amount"]), float(r["asset_area"])
    street = (r.get("street") or "").strip()
    house = str(r.get("house_num") or "").strip()
    address = f"{street} {house}".strip() if street else ""
    settlement = r["settlement"]
    return (
        str(r["deal_date"])[:10], amount, amount, r.get("deal_nature"), area, r.get("rooms"),
        None, 1.0, amount / area, settlement, codes.get(settlement),
        None if r.get("gush") is None else str(r["gush"]),
        None if r.get("parcel") is None else str(r["parcel"]),
        None if r.get("sub_parcel") is None else str(r["sub_parcel"]),
        address, int(r["objectid"]),
    )


def select(rows: list[dict], start: date, end: date) -> tuple[list[dict], Counter]:
    """Keep the apartment rows that pass the rules; count what was dropped and why."""
    dropped: Counter = Counter()
    kept: list[dict] = []
    seen: set[int] = set()
    for r in rows:
        d = str(r.get("deal_date") or "")[:10]
        nature = str(r.get("deal_nature") or "")
        if r.get("property_type") != "דירה" or not any(k in nature for k in DWELLING_NATURE):
            dropped["not an apartment"] += 1
            continue
        if not (start.isoformat() <= d <= end.isoformat()):
            dropped["outside the window"] += 1
            continue
        if not r.get("settlement"):
            dropped["no settlement name"] += 1
            continue
        amount, area = r.get("deal_amount"), r.get("asset_area")
        if not amount or amount < 10_000 or not area or not 10 <= area <= 1_000:
            dropped["amount or area outside the rules"] += 1
            continue
        ppm = amount / area
        if not 1_000 <= ppm <= 200_000:
            dropped["price per m2 outside the rules"] += 1
            continue
        if r["objectid"] in seen:
            dropped["repeated row"] += 1
            continue
        seen.add(r["objectid"])
        kept.append(r)
    return kept, dropped


def ingest(conn: sqlite3.Connection, rows: list[dict], start: date, end: date) -> dict:
    ensure_schema(conn)
    kept, dropped = select(rows, start, end)
    codes = settlement_codes(conn)
    before = conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0]
    with conn:
        newest_processed = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0]
        retired = conn.execute(
            "DELETE FROM govmap_deals WHERE date <= ?", (newest_processed or "",)
        ).rowcount
        conn.executemany(
            f"INSERT OR REPLACE INTO govmap_deals ({DEALS_COLUMNS}, objectid) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [to_row(r, codes) for r in kept],
        )
    after = conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0]
    return {
        "read": len(rows), "kept": len(kept), "dropped": dict(dropped),
        "retired_as_processed": retired, "rows_before": before, "rows_after": after,
        "without_code": sum(1 for r in kept if codes.get(r["settlement"]) is None),
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rows", type=Path, help="JSON lines written by pipeline.govmap_window")
    p.add_argument("db", type=Path, help="the SQLite database (nadlan.sqlite)")
    p.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    p.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    conn = sqlite3.connect(args.db)
    try:
        print(ingest(conn, rows, args.start, args.end))
    finally:
        conn.close()
