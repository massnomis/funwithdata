"""Load GovMap raw-layer sales into govmap_deals, beside the processed deals table.

    python -m pipeline.govmap_ingest data/govmap_window.jsonl data/nadlan.sqlite --from 2026-09-18 --to 2026-12-21
    python -m pipeline.govmap_ingest data/govmap_gap.jsonl data/nadlan.sqlite --from 2026-07-01 --to 2026-09-17 --source gap

The raw layer is the Tax Authority's deal layer as over.org.il serves it (pipeline.govmap_window).
Two kinds of row go in, tagged by `source`:

- "window": sales dated after the processed feed's last date (17 Sep 2026). Retired once the
  processed feed reaches their date, so the processed rows win.
- "gap": sales from before that date that have no counterpart in `deals`. A counterpart is a
  processed sale with the same gush, parcel (helka), deal date and amount (rounded to a shekel),
  the match pipeline/crosscheck_govmap.py uses. Rows that already have a counterpart are left out.
  A gap row is retired once the processed feed holds its counterpart.

govmap_deals has the same columns as `deals` in name and order, plus `objectid` and `source`, so a
query can read both with UNION ALL. `deals` itself is never written here, so the nightly refresh
(over_deals.py) cannot touch these rows.

What the raw layer does not give, and how it is filled:
- portion_fraction: always 1.0. A partly sold property is treated as a whole flat, so its price
  per m2 is understated. This is the main caveat.
- year_built: NULL.
- settlement_code: the code the processed feed uses for the same settlement name. Names with no
  processed match keep a NULL code and are left out of settlement-level figures.

Filters follow pipeline/clean.py (amount at least 10,000; area 10-1,000 m2; price per m2
1,000-200,000) and deals.apartments (a dwelling nature). Dropped rows are counted by reason.
"""

from __future__ import annotations

import json
import sqlite3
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
    objectid INTEGER PRIMARY KEY, source TEXT NOT NULL
)
"""
INDEX = "CREATE INDEX IF NOT EXISTS govmap_deals_date ON govmap_deals(date)"
# The view the app reads: processed sales and raw sales, same columns. Created by ensure_schema.
SALES_VIEW = (
    f"CREATE VIEW IF NOT EXISTS sales AS SELECT {DEALS_COLUMNS} FROM deals "
    f"UNION ALL SELECT {DEALS_COLUMNS} FROM govmap_deals"
)
DWELLING_NATURE = ("דירה", "קוטג")  # same test as deals.apartments
SOURCES = ("window", "gap")


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(TABLE)
    conn.execute(INDEX)
    conn.execute("DROP VIEW IF EXISTS sales")
    conn.execute(SALES_VIEW)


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


def match_key(gush, helka, day: str, amount) -> tuple:
    """(gush, parcel, deal date, amount to the shekel), the same key crosscheck_govmap.py uses."""
    return (
        None if gush is None else str(gush).strip(),
        None if helka is None else str(helka).strip(),
        str(day)[:10],
        round(float(amount)) if amount is not None else None,
    )


def processed_keys(conn: sqlite3.Connection, start: date, end: date) -> set[tuple]:
    return {
        match_key(g, h, d, a)
        for g, h, d, a in conn.execute(
            "SELECT gush, helka, date, amount FROM deals WHERE date >= ? AND date <= ?",
            (start.isoformat(), end.isoformat()),
        )
    }


def to_row(r: dict, codes: dict[str, str], source: str) -> tuple:
    amount, area = float(r["deal_amount"]), float(r["asset_area"])
    street = (r.get("street") or "").strip()
    house = str(r.get("house_num") or "").strip()
    address = f"{street} {house}".strip() if street else ""
    settlement = r["settlement"]
    return (
        str(r["deal_date"])[:10],
        amount,
        amount,
        r.get("deal_nature"),
        area,
        r.get("rooms"),
        None,
        1.0,
        amount / area,
        settlement,
        codes.get(settlement),
        None if r.get("gush") is None else str(r["gush"]),
        None if r.get("parcel") is None else str(r["parcel"]),
        None if r.get("sub_parcel") is None else str(r["sub_parcel"]),
        address,
        int(r["objectid"]),
        source,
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
        if not 1_000 <= amount / area <= 200_000:
            dropped["price per m2 outside the rules"] += 1
            continue
        if r["objectid"] in seen:
            dropped["repeated row"] += 1
            continue
        seen.add(r["objectid"])
        kept.append(r)
    return kept, dropped


def retire(conn: sqlite3.Connection) -> dict[str, int]:
    """Drop raw rows the processed feed now covers. Window rows: the processed feed has reached their
    date. Gap rows: the processed feed holds the same sale (same key)."""
    newest_processed = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0] or ""
    window = conn.execute(
        "DELETE FROM govmap_deals WHERE source = 'window' AND date <= ?", (newest_processed,)
    ).rowcount
    gap_rows = conn.execute(
        "SELECT objectid, gush, helka, date, amount FROM govmap_deals WHERE source = 'gap'"
    ).fetchall()
    if not gap_rows:
        return {"window": window, "gap": 0}
    processed = processed_keys(conn, date.min, date.max)
    gone = [oid for oid, g, h, d, a in gap_rows if match_key(g, h, d, a) in processed]
    conn.executemany("DELETE FROM govmap_deals WHERE objectid = ?", [(oid,) for oid in gone])
    return {"window": window, "gap": len(gone)}


def ingest(conn: sqlite3.Connection, rows: list[dict], start: date, end: date, source: str) -> dict:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    ensure_schema(conn)
    kept, dropped = select(rows, start, end)
    codes = settlement_codes(conn)
    skipped_matched = 0
    if source == "gap":
        processed = processed_keys(conn, start, end)
        fresh = []
        for r in kept:
            key = match_key(r.get("gush"), r.get("parcel"), r["deal_date"], r["deal_amount"])
            if key in processed:
                skipped_matched += 1
            else:
                fresh.append(r)
        kept = fresh
    with conn:
        removed = retire(conn)
        conn.executemany(
            f"INSERT OR REPLACE INTO govmap_deals ({DEALS_COLUMNS}, objectid, source) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [to_row(r, codes, source) for r in kept],
        )
    total = conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0]
    return {
        "source": source,
        "read": len(rows),
        "added": len(kept),
        "already_in_processed": skipped_matched,
        "dropped": dict(dropped),
        "retired": removed,
        "rows_in_table": total,
        "without_code": sum(1 for r in kept if codes.get(r["settlement"]) is None),
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rows", type=Path, help="JSON lines written by pipeline.govmap_window")
    p.add_argument("db", type=Path, help="the SQLite database (nadlan.sqlite)")
    p.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    p.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    p.add_argument("--source", choices=SOURCES, default="window")
    args = p.parse_args()
    rows = [
        json.loads(line)
        for line in args.rows.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    conn = sqlite3.connect(args.db)
    try:
        print(ingest(conn, rows, args.start, args.end, args.source))
    finally:
        conn.close()
