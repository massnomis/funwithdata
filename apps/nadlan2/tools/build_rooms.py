"""Median prices by number of rooms, per town, for the latest full year.

Reads the pipeline's deals table read-only with the same rules as nadlan_prices/deals.py
(whole-unit sales, residential property only). Rooms are grouped into four bands. A band
is written for a town only when it has at least MIN_SALES sales. Plain medians: nothing
here adjusts for size, age or location. That adjustment is the price model's job.

Writes data/rooms.json. Small enough to commit.

Run:  NADLAN_DB=/path/to/nadlan.sqlite python3 nadlan2/tools/build_rooms.py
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
OUT = SITE / "data" / "rooms.json"
MIN_SALES = 10
BANDS = [
    ("Up to 2.5 rooms", 0, 2.5),
    ("3 to 3.5 rooms", 3, 3.5),
    ("4 to 4.5 rooms", 4, 4.5),
    ("5 or more rooms", 5, 1000),
]
# Floor-area bands. Half-open on the low side except the first, so every
# whole-unit sale lands in exactly one band.
SIZE_BANDS = [
    ("Up to 60 m²", 0, 60),
    ("Over 60 to 80 m²", 60, 80),
    ("Over 80 to 100 m²", 80, 100),
    ("Over 100 to 130 m²", 100, 130),
    ("Over 130 m²", 130, 1000),
]


def main() -> None:
    meta = json.loads((SITE / "data" / "meta.json").read_text(encoding="utf-8"))
    year = int(meta["latest_full_year"])
    if not DB.exists():
        raise SystemExit(f"Deal database not found: {DB}. Set NADLAN_DB to nadlan.sqlite.")
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, rooms, portion_fraction, "
        "price_per_sqm_normalized AS ppm, settlement_code FROM deals "
        "WHERE date >= ? AND date < ? AND rooms > 0 AND area_sqm > 0 AND amount > 0",
        conn,
        params=[f"{year}-01-01", f"{year + 1}-01-01"],
    )
    conn.close()

    df = apartments(df[full_share(df["portion_fraction"])])
    df["code"] = pd.to_numeric(df["settlement_code"], errors="coerce")
    df = df.dropna(subset=["code", "ppm"])
    df["code"] = df["code"].astype(int)

    towns: dict[str, list] = {}
    for band_i, (_, lo, hi) in enumerate(BANDS):
        sub = df[(df["rooms"] >= lo) & (df["rooms"] <= hi)]
        g = sub.groupby("code").agg(
            n=("amount", "size"),
            price=("amount", "median"),
            ppm=("ppm", "median"),
            area=("area_sqm", "median"),
        )
        for code, r in g.iterrows():
            if r["n"] < MIN_SALES:
                continue
            towns.setdefault(str(code), []).append(
                [
                    band_i,
                    int(r["n"]),
                    int(round(r["price"])),
                    int(round(r["ppm"])),
                    round(float(r["area"]), 1),
                ]
            )

    size_towns: dict[str, list] = {}
    for band_i, (_, lo, hi) in enumerate(SIZE_BANDS):
        sub = df[(df["area_sqm"] > lo) & (df["area_sqm"] <= hi)] if lo else df[df["area_sqm"] <= hi]
        g = sub.groupby("code").agg(
            n=("amount", "size"),
            price=("amount", "median"),
            ppm=("ppm", "median"),
            area=("area_sqm", "median"),
        )
        for code, r in g.iterrows():
            if r["n"] < MIN_SALES:
                continue
            size_towns.setdefault(str(code), []).append(
                [
                    band_i,
                    int(r["n"]),
                    int(round(r["price"])),
                    int(round(r["ppm"])),
                    round(float(r["area"]), 1),
                ]
            )

    body = {
        "year": year,
        "min_sales": MIN_SALES,
        "bands": [b[0] for b in BANDS],
        "size_bands": {
            "bands": [b[0] for b in SIZE_BANDS],
            "min_sales": MIN_SALES,
            "fields": ["band", "sales", "median_price", "median_price_per_m2", "median_area_m2"],
            "note": "Whole-unit residential sales by floor area, plain medians. Bands with fewer than min_sales sales are left out for that town, never guessed.",
            "towns": size_towns,
        },
        "fields": ["band", "sales", "median_price", "median_price_per_m2", "median_area_m2"],
        "note": "Whole-unit residential sales, plain medians. Rooms as recorded by the Tax Authority.",
        "towns": towns,
    }
    OUT.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"year={year} towns={len(towns)} rows={sum(len(v) for v in towns.values())} size={OUT.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
