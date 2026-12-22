"""Long-run quarterly sale-price series per town, from the deal archive, into series_history.

    python build_series_history.py            # reads data/nadlan.sqlite
    python build_series_history.py --db x.sqlite

The Trend tab's ``series`` table is the quarterly series that data.nadlan.gov.il publishes, and it
starts only at 2021-03. This builder makes a series of the same shape for settlements from the
individual deals in the database (1998 on): the median sale price of an apartment per quarter, for
all rooms and for 3, 4 and 5 rooms, with the national median in country_price.

Filters are the ones the rest of the app uses (``deals.apartments`` + ``sales_breakdown.prepare``:
dwellings, full ownership, 15-500 m², ₪100k and up, ₪1,000-₪250,000 a m²). A quarter is written
only when it has enough deals (10 for "all", 5 for one room count), so small towns simply stop at
the year their volume dropped.

Level: the published series is about 6% lower than our median (its own sample rules are not
public). So before the first published quarter, a town's median is multiplied by the median ratio
published / ours over the quarters they share (a ratio splice). A town with no published series
keeps its raw median. The result is a line that meets the published one without a step.

``db.series_table`` shows the published ``series`` rows where they exist and these rows elsewhere.
No Streamlit here.
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import date
from pathlib import Path

import deals as dealmod
import pandas as pd
import sales_breakdown as sb

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "nadlan.sqlite"
ROOMS = ("all", "3", "4", "5")
MIN_DEALS = {"all": 10, "3": 5, "4": 5, "5": 5}

CREATE = """
CREATE TABLE IF NOT EXISTS series_history (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL, rooms TEXT NOT NULL,
    year INTEGER NOT NULL, month INTEGER NOT NULL, price REAL, country_price REAL,
    deals INTEGER, PRIMARY KEY (kind, id, market, rooms, year, month)
)
"""


def _year_chunks(conn: sqlite3.Connection):
    """Prepared deal frames, one year at a time so the whole archive never sits in memory."""
    first, last = conn.execute("SELECT MIN(date), MAX(date) FROM deals").fetchone()
    if not first or not last:
        return
    for year in range(int(first[:4]), int(last[:4]) + 1):
        raw = dealmod.load(conn, date(year, 1, 1), date(year + 1, 1, 1))
        if raw.empty:
            continue
        d = sb.prepare(dealmod.apartments(raw))
        if d.empty:
            continue
        d = d.assign(
            id=pd.to_numeric(d["settlement_code"], errors="coerce"),
            year=d["date"].dt.year,
            month=d["date"].dt.quarter * 3,
        )
        d = d[d["id"] > 0]
        if not d.empty:
            yield d


def _ours(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Our quarterly median per settlement and rooms, and the national median per quarter."""
    parts, nats = [], []
    for d in _year_chunks(conn):
        for rooms in ROOMS:
            sub = d if rooms == "all" else d[d["rooms_b"] == rooms]
            if sub.empty:
                continue
            g = sub.groupby(["id", "year", "month"])["amount"].agg(price="median", deals="size")
            g["rooms"] = rooms
            parts.append(g.reset_index())
            n = sub.groupby(["year", "month"])["amount"].agg(price="median", deals="size")
            n["rooms"] = rooms
            nats.append(n.reset_index())
    cols = ["id", "year", "month", "rooms", "price", "deals"]
    if not parts:
        return pd.DataFrame(columns=cols), pd.DataFrame(
            columns=["year", "month", "rooms", "price", "deals"]
        )
    ours = pd.concat(parts, ignore_index=True)
    ours["id"] = ours["id"].astype(int)
    ours = ours[ours["deals"] >= ours["rooms"].map(MIN_DEALS)]
    nat = pd.concat(nats, ignore_index=True)
    nat = nat[nat["deals"] >= nat["rooms"].map(MIN_DEALS)]
    return ours, nat


def _published(conn: sqlite3.Connection) -> pd.DataFrame:
    try:
        return pd.read_sql_query(
            "SELECT id, rooms, year, month, price, country_price FROM series "
            "WHERE kind='settlement' AND market='buy'",
            conn,
        )
    except sqlite3.OperationalError:
        return pd.DataFrame(columns=["id", "rooms", "year", "month", "price", "country_price"])


def splice(ours: pd.DataFrame, nat: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """Scale our medians to the published series' level by one ratio per town and rooms."""
    out = ours.copy()
    cfactor: dict[str, float] = {}
    if not ours.empty and not published.empty:
        pub = published[["id", "rooms", "year", "month", "price"]].rename(
            columns={"price": "published"}
        )
        m = ours.merge(pub, on=["id", "rooms", "year", "month"], how="inner")
        m = m[m["price"] > 0]
        m["ratio"] = m["published"] / m["price"]
        factor = m.groupby(["id", "rooms"])["ratio"].median().rename("factor")
        out = ours.merge(factor, on=["id", "rooms"], how="left")
        out["factor"] = out["factor"].fillna(1.0)
        out["price"] = out["price"] * out["factor"]
        # one national factor per room count, from the published country price
        ctry = published.drop_duplicates(["rooms", "year", "month"])[
            ["rooms", "year", "month", "country_price"]
        ]
        cm = nat.merge(ctry, on=["rooms", "year", "month"], how="inner")
        cm = cm[cm["price"] > 0]
        cm["ratio"] = cm["country_price"] / cm["price"]
        cfactor = cm.groupby("rooms")["ratio"].median().to_dict()
    out = out.merge(
        nat[["rooms", "year", "month", "price"]],
        on=["rooms", "year", "month"],
        how="left",
        suffixes=("", "_nat"),
    )
    out["country_price"] = out["price_nat"] * out["rooms"].map(cfactor).fillna(1.0)
    out["price"] = out["price"].round(0)
    out["country_price"] = out["country_price"].round(0)
    return out.drop(columns=[c for c in ("factor", "price_nat") if c in out.columns])


def build(conn: sqlite3.Connection, out: sqlite3.Connection | None = None) -> int:
    """Compute the full series from ``conn`` and write it to ``out`` (default: same database)."""
    ours, nat = _ours(conn)
    published = _published(conn)
    if out is None:
        out = conn
    out.execute(CREATE)
    if ours.empty:
        out.execute("DELETE FROM series_history")
        out.commit()
        return 0
    ours = splice(ours, nat, published)
    rows = [
        (
            "settlement",
            int(r.id),
            "buy",
            str(r.rooms),
            int(r.year),
            int(r.month),
            float(r.price),
            float(r.country_price),
            int(r.deals),
        )
        for r in ours.itertuples()
    ]
    with out:
        out.execute("DELETE FROM series_history")
        out.executemany("INSERT INTO series_history VALUES (?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    try:
        n = build(conn)
    finally:
        conn.close()
    print(f"wrote {n:,} series_history rows (settlement, buy, rooms all/3/4/5)")


if __name__ == "__main__":
    main()
