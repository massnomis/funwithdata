"""
Build assets/city_coords.json: one point per Israeli locality, the median of
its bus stops' coordinates.

Store feeds carry a city name but no coordinates, so the maps place each store
at its city's point. The input is a JSON list of stops with "city", "lat" and
"lon" fields (for example a dump of the Stride API's stops). Run from anywhere:

    python3.11 tools/build_city_coords.py --stops path/to/stops.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, APP)

from config import CITY_COORDS_FILE, norm_city  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--stops", required=True, help="JSON list of stops with city/lat/lon")
    args = parser.parse_args()
    with open(args.stops, encoding="utf-8") as f:
        stops = json.load(f)
    points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for stop in stops:
        city, lat, lon = stop.get("city"), stop.get("lat"), stop.get("lon")
        if city and lat and lon and 29.3 < lat < 33.5 and 34.1 < lon < 35.95:
            points[norm_city(city)].append((lat, lon))
    coords = {
        city: [
            round(statistics.median(p[0] for p in pts), 5),
            round(statistics.median(p[1] for p in pts), 5),
        ]
        for city, pts in sorted(points.items())
        if city
    }
    os.makedirs(os.path.dirname(CITY_COORDS_FILE), exist_ok=True)
    with open(CITY_COORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(coords, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(coords)} localities -> {CITY_COORDS_FILE}")


if __name__ == "__main__":
    main()
