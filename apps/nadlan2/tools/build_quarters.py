"""Quarterly median prices per town, for the last 12 quarters.

Reads the pipeline's deals table read-only with the same rules as nadlan_prices/deals.py
(whole-unit sales, residential property only). A quarter is written for a town only when
it has at least MIN_SALES sales. The newest quarter may be partial: it runs to the date
the records end.

Writes data/quarters.json. Small enough to commit.

Run:  NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_quarters.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
PRICES = REPO / "nadlan_prices"
sys.path.insert(0, str(PRICES))
from deals import apartments, full_share  # noqa: E402  (same rules as the pipeline)

DB = Path(os.environ.get("NADLAN_DB", PRICES / "data" / "nadlan.sqlite"))
OUT = SITE / "data" / "quarters.json"
MIN_SALES = 10
QUARTERS = 12


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Deal database not found: {DB}. Set NADLAN_DB to nadlan.sqlite.")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    newest = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0]
    last = pd.Period(pd.Timestamp(newest), freq="Q")
    first = last - (QUARTERS - 1)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, portion_fraction, "
        "price_per_sqm_normalized AS ppm, settlement_code FROM deals "
        "WHERE date >= ? AND area_sqm > 0 AND amount > 0",
        conn,
        params=[first.start_time.date().isoformat()],
    )
    conn.close()

    df = apartments(df[full_share(df["portion_fraction"])])
    df["code"] = pd.to_numeric(df["settlement_code"], errors="coerce")
    df = df.dropna(subset=["code", "ppm"])
    df["code"] = df["code"].astype(int)
    df["q"] = pd.to_datetime(df["date"]).dt.to_period("Q")
    df = df[(df["q"] >= first) & (df["q"] <= last)]

    labels = [str(first + i) for i in range(QUARTERS)]  # e.g. 2025Q4
    index = {label: i for i, label in enumerate(labels)}
    g = df.groupby(["code", "q"]).agg(n=("ppm", "size"), ppm=("ppm", "median")).reset_index()
    g = g[g["n"] >= MIN_SALES]

    towns: dict[str, list] = {}
    for r in g.itertuples(index=False):
        towns.setdefault(str(r.code), []).append([index[str(r.q)], int(r.n), int(round(r.ppm))])

    body = {
        "quarters": labels,
        "min_sales": MIN_SALES,
        "deals_through": str(newest)[:10],
        "partial_last_quarter": True,
        "fields": ["quarter_index", "sales", "median_price_per_m2"],
        "note": "Whole-unit residential sales, plain medians per quarter. The newest quarter runs only to the date in deals_through.",
        "towns": towns,
    }
    OUT.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"quarters={labels[0]}..{labels[-1]} towns={len(towns)} rows={sum(len(v) for v in towns.values())} size={OUT.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
