"""
Build assets/localities.json: every Israeli locality with its CBS code, Hebrew and
English names and a centre point, for store_locations.py.

The source is Mapping Aliyah's open locality layer (mapping_aliyah/data/
localities.geojson.gz: CBS locality list, Wikidata names, OpenStreetMap outlines),
so no download is needed. The centre is the area-weighted centroid of the
locality's largest outline. Run from anywhere:

    python3.11 tools/build_localities.py
"""

from __future__ import annotations

import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
SOURCE = os.path.join(os.path.dirname(APP), "mapping_aliyah", "data", "localities.geojson.gz")
sys.path.insert(0, APP)

from config import LOCALITIES_FILE  # noqa: E402


def ring_centroid(ring: list[list[float]]) -> tuple[float, float, float]:
    """(lon, lat, |area|) of a closed ring, by the shoelace formula."""
    a = cx = cy = 0.0
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1], strict=False):
        cross = x0 * y1 - x1 * y0
        a += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(a) < 1e-12:
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        return sum(xs) / len(xs), sum(ys) / len(ys), 0.0
    return cx / (3 * a), cy / (3 * a), abs(a) / 2


def centre(geometry: dict) -> tuple[float, float]:
    polys = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polys = [polys]
    best = max((ring_centroid(p[0]) for p in polys), key=lambda c: c[2])
    return round(best[1], 5), round(best[0], 5)


def main() -> None:
    with gzip.open(SOURCE, "rt", encoding="utf-8") as f:
        feats = json.load(f)["features"]
    rows = []
    for feat in feats:
        p = feat["properties"]
        he = (p.get("name_he") or "").strip()
        if not he or not feat.get("geometry"):
            continue
        key = p.get("key") or ""
        code = int(key[4:]) if key.startswith("cbs-") and key[4:].isdigit() else None
        lat, lon = centre(feat["geometry"])
        if not (29.3 < lat < 33.5 and 34.1 < lon < 35.95):
            continue
        rows.append(
            {"code": code, "he": he, "en": (p.get("name") or "").strip(), "lat": lat, "lon": lon}
        )
    rows.sort(key=lambda r: r["he"])
    with open(LOCALITIES_FILE, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(rows)} localities -> {LOCALITIES_FILE}")


if __name__ == "__main__":
    main()
