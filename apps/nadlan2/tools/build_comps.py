"""Export recent comparable sales per town for the nadlan2 estimate page.

Reads the pipeline's deals table read-only with the same rules as nadlan_prices/deals.py
(whole-unit sales, residential property only) and keeps the last 24 months.
Writes data/comps/<town code>.json, one file per town, plus data/comps/index.json.

Run:  NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_comps.py
"""

from __future__ import annotations

import json
import os
import shutil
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
OUT = SITE / "data" / "comps"
MONTHS = 24


def clean_num(v, digits=0):
    if pd.isna(v):
        return None
    return round(float(v), digits) if digits else int(round(float(v)))


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Deal database not found: {DB}. Set NADLAN_DB to nadlan.sqlite.")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    newest = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0]
    since = (pd.Timestamp(newest) - pd.DateOffset(months=MONTHS)).date().isoformat()
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, rooms, year_built, portion_fraction, "
        "price_per_sqm_normalized AS ppm, settlement_code, gush, helka "
        "FROM deals WHERE date >= ? AND settlement_code IS NOT NULL AND area_sqm > 0 AND amount > 0",
        conn,
        params=[since],
    )
    conn.close()

    df = apartments(df[full_share(df["portion_fraction"])])
    df["code"] = pd.to_numeric(df["settlement_code"], errors="coerce")
    df = df.dropna(subset=["code", "date", "amount", "area_sqm"])
    df["code"] = df["code"].astype(int)
    df["parcel"] = (
        df["gush"].fillna("").astype(str).str.strip()
        + "-"
        + df["helka"].fillna("").astype(str).str.strip()
    )
    df = df.sort_values("date", ascending=False)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    counts = {}
    for code, g in df.groupby("code", sort=True):
        rows = [
            [
                str(r.date)[:10],
                clean_num(r.amount),
                clean_num(r.area_sqm, 1),
                clean_num(r.rooms, 1) or None,  # 0 means "not recorded"
                clean_num(r.year_built) or None,
                clean_num(r.ppm),
                r.parcel,
            ]
            for r in g.itertuples(index=False)
        ]
        counts[str(code)] = len(rows)
        body = {"code": int(code), "rows": rows}
        (OUT / f"{code}.json").write_text(
            json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    index = {
        "deals_through": str(newest)[:10],
        "since": since,
        "months": MONTHS,
        "fields": ["date", "price", "area_m2", "rooms", "built", "price_per_m2", "parcel"],
        "rule": "Whole-unit sales of residential property, as in the pipeline. Last 24 months.",
        "towns": counts,
    }
    (OUT / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    total = sum(f.stat().st_size for f in OUT.glob("*.json"))
    print(
        f"towns={len(counts)} sales={sum(counts.values())} since={since} size={total / 1024 / 1024:.1f} MB"
    )


if __name__ == "__main__":
    main()
