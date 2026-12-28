"""Export Hot Streets / Sexy Neighbourhoods data for the nadlan2 streets page.

Static precompute, run on the PC where the deal database and
``apps/nadlan_prices/history_data`` (parcel outlines) live. It reuses the
legacy pure functions rather than reimplementing them:

- ``street_ranks.window_sales`` / ``summarise`` / ``meets_minimum`` for the
  ranked street table (24-month window, at least 8 sales per street),
- ``street_map.place`` to put streets on their sale parcels and
  ``street_map.street_segments`` for the fitted line through parcel centres
  (not a surveyed centreline; it breaks across gaps with no sales).

Writes ``data/streets/index.json`` (nationwide top 50, town counts, honest
caption fields) plus ``data/streets/<town code>.json`` per town with ranked
streets, fitted segments, sale-parcel dots, a rank-badge point for the top
10, the 10 most recent sales per street, and the town's Sexy Neighbourhoods
heat list from the already-exported ``data/hoods.geojson`` (ranked, at
least 5 sales). The output folder is gitignored, like comps/ and parcels/.

The legacy imports happen inside ``main`` only: ``street_ranks`` pulls in
Streamlit/pydeck, which exist in the nadlan_prices environment on the PC
but are not needed to test the emit shape (``assemble``) here.

Run:  NADLAN_DB=/path/to/nadlan.sqlite python3 apps/nadlan2/tools/build_streets.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
PRICES = Path(os.environ.get("NADLAN_PRICES", REPO / "nadlan_prices"))
OUT = SITE / "data" / "streets"

WINDOW_MONTHS = 24
MIN_SALES = 8
TOP_N = 50
BADGES = 10
RECENT_CAP = 10
HOOD_MIN_SALES = 5

CAPTION = {
    "window": f"Last {WINDOW_MONTHS} months of sales",
    "min_sales": f"Only streets with at least {MIN_SALES} sales are ranked",
    "line": (
        "Each line is fitted through the centres of the sale parcels (the dots); "
        "it is not a surveyed street centreline and it breaks across long gaps with no sales"
    ),
    "colour": "Green is cheaper per m², red is dearer; the figures are in the list and panel",
    "hoods": (
        f"Neighbourhoods need at least {HOOD_MIN_SALES} sales in the last 12 months for a figure; "
        "grey neighbourhoods have too few sales and show no figure"
    ),
}


def clean(v, digits=0):
    """NaN/None -> None, numpy scalars -> plain rounded numbers for JSON."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, str):
        return v or None
    return round(float(v), digits) if digits else int(round(float(v)))


def hood_heat(features: list[dict], code: int) -> dict:
    """Sexy Neighbourhoods for one town from exported hoods.geojson features.

    Ranked dearest first; only neighbourhoods with at least HOOD_MIN_SALES
    sales get a figure. The rest are counted, never figured.
    """
    mine = [f["properties"] for f in features if f["properties"].get("code") == code]
    ranked = sorted(
        (p for p in mine if (p.get("deals") or 0) >= HOOD_MIN_SALES and p.get("ppm")),
        key=lambda p: -p["ppm"],
    )
    return {
        "hoods": [
            {
                "rank": i + 1,
                "id": str(p["id"]),
                "hood": p["hood"],
                "median_ppm": clean(p["ppm"]),
                "deals": clean(p["deals"]),
            }
            for i, p in enumerate(ranked)
        ],
        "hoods_below_min": len(mine) - len(ranked),
        "hood_min_sales": HOOD_MIN_SALES,
    }


def _badge_point(dots: list[list]) -> list | None:
    """The sale parcel nearest the street's middle (a real parcel, as in
    street_map.badges), or None when the street is not placed."""
    if not dots:
        return None
    lons = sorted(d[0] for d in dots)
    lats = sorted(d[1] for d in dots)
    mid_lon, mid_lat = lons[len(lons) // 2], lats[len(lats) // 2]
    best = min(dots, key=lambda d: (d[0] - mid_lon) ** 2 + (d[1] - mid_lat) ** 2)
    return [best[0], best[1]]


def _recent(sales: pd.DataFrame, cap: int = RECENT_CAP) -> list[dict]:
    rows = sales.sort_values("date", ascending=False).head(cap)
    return [
        {
            "date": str(r.date)[:10],
            "address": clean(r.addresses) if isinstance(r.addresses, str) else None,
            "rooms": clean(r.rooms, 1) or None,
            "area_m2": clean(r.area_sqm, 1),
            "amount": clean(r.amount),
            "ppm": clean(r.ppm),
        }
        for r in rows.itertuples(index=False)
    ]


def _street_record(row, rank, code, dots, segment_fn, recent) -> dict:
    segments = [
        [[round(float(x), 6), round(float(y), 6)] for x, y in seg]
        for seg in segment_fn([(d[0], d[1]) for d in dots])
    ]
    return {
        "rank": int(rank),
        "code": int(code) if code is not None else None,
        "settlement": str(row.settlement),
        "street": str(row.street),
        "hood": row.neighbourhood if isinstance(row.neighbourhood, str) else None,
        "sales": clean(row.sales),
        "median_ppm": clean(row.median_ppm),
        "q25_ppm": clean(row.q25_ppm),
        "q75_ppm": clean(row.q75_ppm),
        "median_amount": clean(row.median_amount),
        "town_median_ppm": clean(row.town_median_ppm),
        "premium_town_pct": clean(row.premium_town_pct, 1),
        "hood_median_ppm": clean(row.hood_median_ppm),
        "premium_hood_pct": clean(row.premium_hood_pct, 1),
        "segments": segments,
        "dots": dots,
        "badge": _badge_point(dots) if rank <= BADGES else None,
        "placed": bool(dots),
        "recent": recent,
    }


def assemble(table, sales, dots, segment_fn, hoods_features, deals_through):
    """Build (index, {code: town payload}) from already-computed frames.

    ``table`` is street_ranks.summarise output, ``sales`` its window_sales,
    ``dots`` street_map.place(...).parcels for the qualifying streets (one
    row per sale parcel, with settlement/street/lon/lat/parcel_sales), and
    ``segment_fn`` is street_map.street_segments. Pure apart from those
    inputs, so tests can feed it synthetic frames.
    """
    qualifying = table[table["sales"] >= MIN_SALES].copy()
    qualifying = qualifying.sort_values(
        ["settlement", "median_ppm"], ascending=[True, False]
    ).reset_index(drop=True)

    # Settlement name -> CBS code, from the sales themselves (mode per town).
    code_of = {}
    if not sales.empty and "settlement_code" in sales:
        for name, group in sales.groupby("settlement"):
            codes = pd.to_numeric(group["settlement_code"], errors="coerce").dropna()
            if len(codes):
                code_of[str(name)] = int(codes.mode().iloc[0])

    dots_of: dict[tuple[str, str], list[list]] = {}
    if dots is not None and not dots.empty:
        for r in dots.itertuples(index=False):
            dots_of.setdefault((str(r.settlement), str(r.street)), []).append(
                [round(float(r.lon), 6), round(float(r.lat), 6), clean(r.parcel_sales) or 1]
            )

    sales_of: dict[tuple[str, str], pd.DataFrame] = {}
    if not sales.empty:
        addressed = sales.dropna(subset=["street"])
        for key, group in addressed.groupby(["settlement", "street"], sort=False):
            sales_of[(str(key[0]), str(key[1]))] = group

    def record(row, rank):
        key = (str(row.settlement), str(row.street))
        return _street_record(
            row,
            rank,
            code_of.get(key[0]),
            dots_of.get(key, []),
            segment_fn,
            _recent(sales_of[key]) if key in sales_of else [],
        )

    towns: dict[int, dict] = {}
    unmapped = []
    for settlement, group in qualifying.groupby("settlement", sort=True):
        code = code_of.get(str(settlement))
        if code is None:
            unmapped.append(str(settlement))
            continue
        streets = [record(row, i + 1) for i, row in enumerate(group.itertuples(index=False))]
        placed = sum(1 for s in streets if s["placed"])
        towns[code] = {
            "code": code,
            "settlement": str(settlement),
            "deals_through": deals_through,
            "window_months": WINDOW_MONTHS,
            "min_sales": MIN_SALES,
            "placed": placed,
            "total": len(streets),
            "caption": dict(CAPTION, placed=f"{placed} of {len(streets)} ranked streets are placed on the map"),
            "streets": streets,
            **hood_heat(hoods_features, code),
        }

    top = qualifying.sort_values("median_ppm", ascending=False).head(TOP_N)
    nationwide = [record(row, i + 1) for i, row in enumerate(top.itertuples(index=False))]
    nat_placed = sum(1 for s in nationwide if s["placed"])

    index = {
        "deals_through": deals_through,
        "window_months": WINDOW_MONTHS,
        "min_sales": MIN_SALES,
        "top_n": TOP_N,
        "recent_cap": RECENT_CAP,
        "caption": dict(
            CAPTION,
            placed=f"{nat_placed} of {len(nationwide)} nationwide streets are placed on the map",
        ),
        "towns": {
            str(code): {
                "settlement": t["settlement"],
                "streets": t["total"],
                "placed": t["placed"],
                "hoods": len(t["hoods"]),
            }
            for code, t in sorted(towns.items())
        },
        "unmapped_settlements": unmapped,
        "nationwide": {"placed": nat_placed, "total": len(nationwide), "streets": nationwide},
    }
    return index, towns


def write(index: dict, towns: dict[int, dict], out: Path = OUT) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for code, payload in towns.items():
        (out / f"{code}.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
    (out / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=os.environ.get("NADLAN_DB", PRICES / "data" / "nadlan.sqlite"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    db = Path(args.db)
    if not db.exists():
        raise SystemExit(f"Deal database not found: {db}. Set NADLAN_DB to nadlan.sqlite.")
    sys.path.insert(0, str(PRICES))
    try:
        import sales_breakdown
        import street_map
        import street_ranks
    except ImportError as err:  # Streamlit/pydeck live in the legacy env on the PC
        raise SystemExit(
            f"Legacy street modules need the nadlan_prices environment ({err}). "
            "Run with that environment's python, on the PC where the DB and history_data live."
        ) from err

    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        # Same load as the legacy tab (base_deals): from 2022, dwellings at
        # full ownership, cleaned; window_sales then cuts the 24 months.
        deals = sales_breakdown.load_prepared(conn, date(2022, 1, 1))
    finally:
        conn.close()
    if deals.empty:
        raise SystemExit("No prepared deals loaded; nothing to export.")
    deals_through = str(deals["date"].max())[:10]

    sales = street_ranks.window_sales(deals, WINDOW_MONTHS)
    table = street_ranks.summarise(sales)
    qualifying = street_ranks.meets_minimum(table, MIN_SALES)
    # place() sorts by rank; per-town rank keeps each town dearest-last.
    qualifying = qualifying.sort_values(
        ["settlement", "median_ppm"], ascending=[True, False]
    ).reset_index(drop=True)
    qualifying["rank"] = qualifying.groupby("settlement").cumcount() + 1
    placed = street_map.place(qualifying, sales)

    hoods_path = SITE / "data" / "hoods.geojson"
    hoods_features = (
        json.loads(hoods_path.read_text(encoding="utf-8"))["features"]
        if hoods_path.exists()
        else []
    )
    index, towns = assemble(
        table, sales, placed.parcels, street_map.street_segments, hoods_features, deals_through
    )
    out = Path(args.out)
    write(index, towns, out)
    total = sum(f.stat().st_size for f in out.glob("*.json"))
    print(
        f"towns={len(towns)} streets={sum(t['total'] for t in towns.values())} "
        f"placed={sum(t['placed'] for t in towns.values())} "
        f"nationwide={index['nationwide']['total']} deals_through={deals_through} "
        f"size={total / 1024 / 1024:.1f} MB -> {out}"
    )


if __name__ == "__main__":
    main()
