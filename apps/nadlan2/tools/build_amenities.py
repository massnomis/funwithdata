"""Count OpenStreetMap amenities near each town centre for the nadlan2 town page.

Reads nadlan_prices/sources/amenities.csv (parks, schools, kindergartens, viewpoints as
extracted from OpenStreetMap) and the town centres in data/towns.json. For each town,
counts the points within 1 km and within 3 km, straight-line from the town centre.
Writes data/amenities.json. Counts only: nothing here links amenities to prices.

Run:  python3 nadlan2/tools/build_amenities.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
SRC = REPO / "nadlan_prices" / "sources" / "amenities.csv"
OUT = SITE / "data" / "amenities.json"
RADII_KM = [1, 3]
LABELS = {
    "park": "Parks",
    "school": "Schools",
    "kindergarten": "Kindergartens",
    "viewpoint": "Viewpoints",
}
EARTH_KM = 6371.0


def main() -> None:
    am = pd.read_csv(SRC).dropna(subset=["lat", "lon", "category"])
    am = am[am["category"].isin(LABELS)]
    towns = json.loads((SITE / "data" / "towns.json").read_text(encoding="utf-8"))
    towns = [t for t in towns if t.get("lat") is not None and t.get("lon") is not None]

    tlat = np.radians(np.array([t["lat"] for t in towns]))[:, None]
    tlon = np.radians(np.array([t["lon"] for t in towns]))[:, None]
    out = {}
    for cat in LABELS:
        sub = am[am["category"] == cat]
        alat = np.radians(sub["lat"].to_numpy())[None, :]
        alon = np.radians(sub["lon"].to_numpy())[None, :]
        # haversine distance in km, towns x amenities, in blocks to keep memory small
        counts = {r: np.zeros(len(towns), dtype=int) for r in RADII_KM}
        for start in range(0, len(towns), 100):
            sl = slice(start, start + 100)
            a = (
                np.sin((alat - tlat[sl]) / 2) ** 2
                + np.cos(tlat[sl]) * np.cos(alat) * np.sin((alon - tlon[sl]) / 2) ** 2
            )
            d = 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            for r in RADII_KM:
                counts[r][sl] = (d <= r).sum(axis=1)
        for i, t in enumerate(towns):
            out.setdefault(str(t["code"]), {})[cat] = [int(counts[r][i]) for r in RADII_KM]

    body = {
        "radii_km": RADII_KM,
        "categories": LABELS,
        "source": "OpenStreetMap extract in nadlan_prices/sources/amenities.csv. Straight-line distance from the town centre. Incomplete and uneven between towns.",
        "towns": out,
    }
    OUT.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"towns={len(out)} amenities={len(am)} size={OUT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
