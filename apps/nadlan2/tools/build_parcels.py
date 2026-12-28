"""Export per-settlement parcel sale histories for the nadlan2 parcel lookup.

Reads the pipeline's deals table read-only and applies the same rules as
nadlan_prices/deals.py: whole-unit sales only, residential property only.
Each parcel (gush + helka) keeps its sale count, median price per m2, the newest
address the register gives, and its most recent sales.

Writes data/parcels/<settlement code>.json and data/parcels/index.json.

Run:  NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_parcels.py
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
OUT = SITE / "data" / "parcels"
RECENT = 10  # reported deals kept per parcel, newest first


def clean_num(v, digits=0):
    if pd.isna(v):
        return None
    return round(float(v), digits) if digits else int(round(float(v)))


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Deal database not found: {DB}. Set NADLAN_DB to nadlan.sqlite.")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, rooms, year_built, portion_fraction, "
        "price_per_sqm_normalized AS ppm, settlement_code, gush, helka, sub_parcel, addresses "
        "FROM deals WHERE gush IS NOT NULL AND helka IS NOT NULL AND amount > 0 AND area_sqm > 0",
        conn,
    )
    conn.close()

    df = df[full_share(df["portion_fraction"])]
    df = apartments(df)
    df["code"] = pd.to_numeric(df["settlement_code"], errors="coerce")
    df["gush"] = df["gush"].astype(str).str.strip()
    df["helka"] = df["helka"].astype(str).str.strip()
    df["addresses"] = df["addresses"].where(df["addresses"].fillna("").str.strip() != "")
    df = df.dropna(subset=["date", "code", "amount"])
    df["code"] = df["code"].astype(int)
    df = df.sort_values("date", ascending=False)

    keys = ["code", "gush", "helka"]
    df["rank"] = df.groupby(keys, sort=False).cumcount()
    agg = (
        df.groupby(keys, sort=False)
        .agg(n=("amount", "size"), ppm=("ppm", "median"), addr=("addresses", "first"))
        .reset_index()
    )
    recent = df[df["rank"] < RECENT]

    sales: dict[tuple, list] = {}
    for r in recent.itertuples(index=False):
        sales.setdefault((r.code, r.gush, r.helka), []).append(
            [
                str(r.date)[:10],
                clean_num(r.amount),
                clean_num(r.area_sqm, 1),
                clean_num(r.rooms, 1) or None,  # 0 means "not recorded" in the register
                clean_num(r.year_built) or None,
                clean_num(r.ppm),
                None
                if pd.isna(r.sub_parcel) or not str(r.sub_parcel).strip()
                else str(r.sub_parcel).strip(),  # unit, by sub-parcel
            ]
        )

    by_code: dict[int, dict] = {}
    for r in agg.itertuples(index=False):
        k = (r.code, r.gush, r.helka)
        by_code.setdefault(r.code, {})[f"{r.gush}-{r.helka}"] = {
            "n": int(r.n),
            "m": clean_num(r.ppm),
            "a": None if pd.isna(r.addr) else str(r.addr),
            "s": sales.get(k, []),
        }

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for code, parcels in sorted(by_code.items()):
        body = {"code": code, "parcels": parcels}
        (OUT / f"{code}.json").write_text(
            json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )

    index = {
        "deals_through": str(df["date"].max())[:10],
        "recent_per_parcel": RECENT,
        "rule": "Whole-unit sales of residential property, as in the pipeline. Parcel = gush (block) and helka (parcel).",
        "settlements": {str(c): len(p) for c, p in sorted(by_code.items())},
    }
    (OUT / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    total = sum(f.stat().st_size for f in OUT.glob("*.json"))
    print(
        f"settlements={len(by_code)} parcels={len(agg)} files={len(by_code) + 1} size={total / 1024 / 1024:.1f} MB"
    )


if __name__ == "__main__":
    main()
