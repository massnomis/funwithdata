"""Older resale deals from the over.org.il SQL console, into the same deals table.

    python over_history.py                        # every over_deals_YYYY.csv from 2022 to 2023
    python over_history.py --from-year 2015       # go further back (the exports must be on disk)
    python over_history.py --dir some/folder      # another folder of exports

The app keeps about five years (2022 on, see KEEP_FROM_YEAR). Older exports stay on disk but are
not loaded. The API downloader (over_deals.py) fetches from 2024 on, so files for 2024 and later
are skipped here. These files are the full-table exports from the console (query: all rows whose
deal year is YYYY). Each file is loaded in one transaction, and a year's rows are replaced when its
file is loaded again, so re-running is safe.

Column mapping (console name -> deals column): deal_date -> date (DD/MM/YYYY, DD.MM.YYYY and
YYYY-MM-DD are all accepted), deal_amount -> amount, deal_nature -> nature, asset_area -> area_sqm,
room_num -> rooms, portion -> portion_fraction, chelka -> helka, sub_chelka -> sub_parcel.
price_per_sqm_normalized is worked out as amount / (area x portion), the same formula the API uses
(it matched 19,984 of 20,000 sampled 2024 rows). Rows with no usable date are skipped and counted.
The console export has no address column, so these rows have no addresses.

Source caveat (as on the About tab): values are declared amounts, not verified market prices.
No Streamlit here.
"""

from __future__ import annotations

import argparse
import csv
import re
import sqlite3
import sys
from pathlib import Path

import db as nadlan_db
from over_deals import SCHEMA

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE / "data" / "over_deals_csv"
API_FIRST_YEAR = 2024  # over_deals.py fetches from this year on
KEEP_FROM_YEAR = 2022  # the app keeps about five years of resale deals; older years are not loaded
FILE_RE = re.compile(r"over_deals_(\d{4})\.csv$")

INSERT = "INSERT INTO deals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"


def iso_date(text: str) -> str | None:
    """'21/02/2024', '21.02.2024' and '2024-02-21' all become '2024-02-21'; anything else is None."""
    s = (text or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    m = re.fullmatch(r"(\d{2})[/.](\d{2})[/.](\d{4})", s)
    if m:
        day, month, year = m.groups()
        return f"{year}-{month}-{day}"
    return None


def num(text: str | None) -> float | None:
    s = (text or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def row_for_deals(r: dict) -> tuple | None:
    """One console row as a deals row, or None if its date cannot be read."""
    date = iso_date(r.get("deal_date", ""))
    if date is None:
        return None
    amount = num(r.get("deal_amount"))
    area = num(r.get("asset_area"))
    portion = num(r.get("portion"))
    ppm = (
        amount / (area * portion)
        if amount and area and portion and amount > 0 and area > 0 and portion > 0
        else None
    )
    year_built = num(r.get("year_built"))
    return (
        date,
        amount,
        num(r.get("declared_amount")),
        (r.get("deal_nature") or "").strip() or None,
        area,
        num(r.get("room_num")),
        int(year_built) if year_built else None,  # 0 means no year on file
        portion,
        ppm,
        (r.get("settlement") or "").strip() or None,
        (r.get("settlement_code") or "").strip() or None,
        (r.get("gush") or "").strip() or None,
        (r.get("chelka") or "").strip() or None,
        (r.get("sub_chelka") or "").strip() or None,
        None,
    )


def year_of_file(path: Path) -> int | None:
    m = FILE_RE.search(path.name)
    return int(m.group(1)) if m else None


def load_file(conn: sqlite3.Connection, path: Path, year: int) -> tuple[int, int]:
    """Replace this year's rows with the file's rows. Returns (stored, skipped)."""
    rows, skipped = [], 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out = row_for_deals(r)
            if out is None:
                skipped += 1
                continue
            if not out[0].startswith(f"{year}-"):
                raise ValueError(f"{path.name}: row dated {out[0]} is not in {year}")
            rows.append(out)
    with conn:  # one transaction per year
        conn.execute(
            "DELETE FROM deals WHERE date >= ? AND date < ?", (f"{year}-01-01", f"{year + 1}-01-01")
        )
        conn.executemany(INSERT, rows)
    return len(rows), skipped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--dir", type=Path, default=DEFAULT_DIR, help="folder with over_deals_YYYY.csv files"
    )
    p.add_argument(
        "--db", type=Path, default=Path(nadlan_db.DEFAULT_PATH), help="the nadlan database"
    )
    p.add_argument(
        "--from-year",
        type=int,
        default=KEEP_FROM_YEAR,
        help=f"first year to load (default {KEEP_FROM_YEAR})",
    )
    args = p.parse_args(argv)

    files = sorted(
        (y, path)
        for path in args.dir.glob("over_deals_*.csv")
        if (y := year_of_file(path)) is not None
    )
    if not files:
        print(f"no over_deals_YYYY.csv files in {args.dir}", file=sys.stderr)
        return 1

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    try:
        for year, path in files:
            if year >= API_FIRST_YEAR:
                print(f"{path.name}: skipped, the API downloader covers {API_FIRST_YEAR} on")
                continue
            if year < args.from_year:
                print(f"{path.name}: skipped, before {args.from_year}")
                continue
            stored, skipped = load_file(conn, path, year)
            print(
                f"{path.name}: {stored:,} deals stored, {skipped:,} skipped (no readable date)",
                flush=True,
            )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
