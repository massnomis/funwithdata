"""Rent, rental yield and neighbourhood extras for the nadlan2 site.

Writes two small files:

``data/rent.json``
    Per town (settlement): the average monthly rent over the last 12 months with the change
    on the year before, the average by 3, 4 and 5-room apartments where published, and the
    rental yield (yearly rent as a share of purchase price, per the Tax Authority figures
    held by the pipeline).

``data/hood_extra.json``
    Per neighbourhood polygon in ``data/hoods.geojson``: the monthly rent where the pipeline
    has one, and counts of mapped amenities within 1 km and 3 km of the polygon's centre.
    Amenity counts come from the same OpenStreetMap extract as ``build_amenities.py``.

Neighbourhood rent is matched to the map polygons by settlement code and name. Names differ
slightly between the two sources, so both are normalised (quotes, hyphens and spaces removed).
Ambiguous matches are skipped. The match counts are printed.

Reads the deal database read-only. Set ``NADLAN_DB`` and, if the pipeline is not next to
this repo, ``NADLAN_PRICES`` (the folder holding ``sources/`` and ``data/nadlan.sqlite``).

Run:  NADLAN_PRICES=/path/to/nadlan_prices python3 nadlan2/tools/build_extras.py
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
PRICES = Path(os.environ.get("NADLAN_PRICES", REPO / "nadlan_prices"))
DB = Path(os.environ.get("NADLAN_DB", PRICES / "data" / "nadlan.sqlite"))
AMENITIES = PRICES / "sources" / "amenities.csv"
HOODS = SITE / "data" / "hoods.geojson"
OUT_RENT = SITE / "data" / "rent.json"
OUT_HOOD = SITE / "data" / "hood_extra.json"

RADII_KM = [1, 3]
CATEGORIES = {
    "park": "Parks",
    "school": "Schools",
    "kindergarten": "Kindergartens",
    "viewpoint": "Viewpoints",
}
ROOM_KEYS = ["3", "4", "5"]
EARTH_KM = 6371.0
_STRIP = re.compile(r"[\s'\"׳״’‘\-]+")


def key(name: str) -> str:
    """Normalise a neighbourhood name so the two sources line up."""
    return _STRIP.sub("", name or "")


def round_or_none(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), nd)


def town_rent(db: sqlite3.Connection) -> dict:
    rows = db.execute(
        """SELECT s.id, s.rooms, s.last_year_avg, s.change_pct
           FROM summary s WHERE s.kind='settlement' AND s.market='rent'"""
    ).fetchall()
    yields = {
        int(i): y
        for i, y in db.execute(
            "SELECT id, yield FROM indexes WHERE kind='settlement' AND market='buy' AND yield IS NOT NULL"
        )
    }
    towns: dict[str, dict] = defaultdict(
        lambda: {"rent": None, "rent_chg": None, "rooms": {}, "yield": None}
    )
    for sid, rooms, avg, chg in rows:
        t = towns[str(sid)]
        if rooms == "all":
            t["rent"] = round_or_none(avg, 0)
            t["rent_chg"] = round_or_none(chg, 1)
        elif rooms in ROOM_KEYS and avg is not None:
            t["rooms"][rooms] = round_or_none(avg, 0)
    for sid, y in yields.items():
        towns[str(sid)]["yield"] = round_or_none(y, 2)
    # keep only towns with at least one published figure
    return {
        k: v
        for k, v in towns.items()
        if v["rent"] is not None or v["yield"] is not None or v["rooms"]
    }


def hood_rents(db: sqlite3.Connection) -> list[tuple[int, int, str, float]]:
    return db.execute("SELECT id, settlement_id, name, price FROM neighborhood_rent").fetchall()


def amenity_counts(centres: np.ndarray, am: pd.DataFrame) -> dict[str, np.ndarray]:
    """Counts per centre within each radius, for each category. centres: (n, 2) lat, lon in degrees."""
    tlat = np.radians(centres[:, 0])[:, None]
    tlon = np.radians(centres[:, 1])[:, None]
    out = {}
    for cat in CATEGORIES:
        sub = am[am["category"] == cat]
        alat = np.radians(sub["lat"].to_numpy())[None, :]
        alon = np.radians(sub["lon"].to_numpy())[None, :]
        counts = {r: np.zeros(len(centres), dtype=int) for r in RADII_KM}
        for start in range(0, len(centres), 200):
            sl = slice(start, start + 200)
            a = (
                np.sin((alat - tlat[sl]) / 2) ** 2
                + np.cos(tlat[sl]) * np.cos(alat) * np.sin((alon - tlon[sl]) / 2) ** 2
            )
            d = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            for r in RADII_KM:
                counts[r][sl] = (d <= r).sum(axis=1)
        out[cat] = np.stack([counts[r] for r in RADII_KM], axis=1)
    return out


def main() -> None:
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)

    # Only towns that have a page on the site (towns.json), so every entry can be reached.
    site_codes = {
        str(t["code"])
        for t in json.loads((SITE / "data" / "towns.json").read_text(encoding="utf-8"))
    }
    rent_towns = {k: v for k, v in town_rent(db).items() if k in site_codes}
    rent = {
        "fields": {
            "rent": "Average monthly rent, last 12 months, all sizes (₪)",
            "rent_chg": "Change in that average on the year before (%)",
            "rooms": "Average monthly rent by room count, where published (₪)",
            "yield": "Rental yield, yearly rent as a share of purchase price (%)",
        },
        "note": "Tax Authority figures as processed by the pipeline. Averages of rented homes, not adjusted for size, age or location.",
        "towns": rent_towns,
    }
    OUT_RENT.write_text(
        json.dumps(rent, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"rent: towns={len(rent['towns'])} with_rent={sum(1 for v in rent['towns'].values() if v['rent'])} with_yield={sum(1 for v in rent['towns'].values() if v['yield'] is not None)}"
    )

    # Neighbourhood rent: index by (settlement code, normalised name); skip ambiguous keys.
    by_key: dict[tuple[int, str], list[float]] = defaultdict(list)
    for _id, sid, name, price in hood_rents(db):
        by_key[(int(sid), key(name))].append(float(price))

    feats = json.loads(HOODS.read_text(encoding="utf-8"))["features"]
    centres = []
    for f in feats:
        p = shape(f["geometry"]).representative_point()
        centres.append((p.y, p.x))
    centres_arr = np.array(centres)
    am_df = pd.read_csv(AMENITIES).dropna(subset=["lat", "lon", "category"])
    am_df = am_df[am_df["category"].isin(CATEGORIES)]
    counts = amenity_counts(centres_arr, am_df)

    hoods = {}
    matched = ambiguous = 0
    for i, f in enumerate(feats):
        p = f["properties"]
        entry: dict = {"amen": {cat: counts[cat][i].tolist() for cat in CATEGORIES}}
        k = (int(p["code"]), key(p["hood"]))
        vals = by_key.get(k)
        if vals and len(vals) == 1:
            entry["rent"] = round_or_none(vals[0], 0)
            matched += 1
        elif vals:
            ambiguous += 1
        hoods[str(p["id"])] = entry

    body = {
        "radii_km": RADII_KM,
        "categories": CATEGORIES,
        "note": "Monthly rent from the pipeline where the name matches the map. Amenity counts are straight-line from the middle of the neighbourhood polygon, from OpenStreetMap, and incomplete.",
        "hoods": hoods,
    }
    OUT_HOOD.write_text(
        json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"hoods: polygons={len(feats)} rent_matched={matched} ambiguous_skipped={ambiguous} size={OUT_HOOD.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
