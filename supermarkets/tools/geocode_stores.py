"""Place each live store on its street, then in its neighbourhood.

1. Geocode each live store's street address (OpenStreetMap Nominatim, one request a second,
   every answer kept in the cache folder, so a rerun only asks the new addresses).
2. Find the neighbourhood polygon (Israel Mapping Center, nadlan_prices/sources/
   neighbourhoods.geojson) that holds the point, and keep it only if the polygon belongs to
   the store's own town.

Writes into the cache folder (not the code):
  store_points.json      store_id -> [lat, lon, neighbourhood index or null]
  neighbourhoods.geojson every neighbourhood polygon in the country, with its id

Run by hand, from the supermarkets folder:
  python3 tools/geocode_stores.py /path/to/neighbourhoods.geojson [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.getcwd())  # run from the supermarkets folder that holds the data layer

import data as D  # noqa: E402
import store_locations as SL  # noqa: E402
from config import CACHE_DIR  # noqa: E402

POINTS_FILE = os.path.join(CACHE_DIR, "store_points.json")
HOODS_FILE = os.path.join(CACHE_DIR, "neighbourhoods.geojson")
PINS_FILE = os.path.join(CACHE_DIR, "store_pins.csv")  # hand-placed stores: store_id,lat,lon
UNPLACED_FILE = os.path.join(CACHE_DIR, "unplaced_stores.csv")  # what still needs a pin


def query_for(address: str, city: str) -> str:
    return f"{address.strip()}, {city.strip()}, Israel"


def street_for(address: str) -> str:
    """The street alone: no house number, floor or entrance. Nominatim often knows the street
    but not the exact number, and a street point is still on the right block."""
    s = re.sub(r"\s*(קומה|קומות|כניסה)\b.*$", "", str(address or "").strip())
    s = re.sub(r"^\d+[\w\-/]*\s+", "", s)  # number first
    s = re.sub(r"[\s,]*\d+[\w\-/]*\s*$", "", s)  # number last
    return s.strip(" ,")


def load_pins() -> dict[str, list]:
    """store_id -> [lat, lon] from the hand-placed pins file, if there is one."""
    if not os.path.exists(PINS_FILE):
        return {}
    import csv

    pins: dict[str, list] = {}
    with open(PINS_FILE, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = (row.get("store_id") or "").strip()
            try:
                lat, lon = float(row["lat"]), float(row["lon"])
            except (TypeError, ValueError, KeyError):
                continue  # a blank or bad row is skipped, not fatal
            if sid:
                pins[sid] = [lat, lon]
    return pins


def _same_town(a: str, b: str) -> bool:
    def key(s: str) -> str:
        return re.sub(r"[\s\-'\"׳״()]", "", str(s or ""))

    return bool(key(a)) and key(a) == key(b)


def locate(stores, asker, limit: int | None = None, pins: dict | None = None) -> dict[str, list]:
    """Geocode every live store with an address, then fall back to the street alone.
    Hand-placed pins win over both. Returns store_id -> [lat, lon, query]."""
    found: dict[str, list] = {}
    todo = stores[stores["is_live"] & (stores["address"].fillna("").str.strip() != "")]
    asked = 0

    def ask(q: str):
        nonlocal asked
        if q not in asker.cache and limit is not None and asked >= limit:
            return None
        if q not in asker.cache:
            asked += 1
        return asker(q)

    for row in todo.itertuples(index=False):
        q = query_for(row.address, row.city or "")
        hit = ask(q)
        if not hit:
            street = street_for(row.address)
            if street and street != row.address.strip():
                q = query_for(street, row.city or "")
                hit = ask(q)
        if hit:
            found[row.store_id] = [hit[0], hit[1], q]
    for sid, (lat, lon) in (pins or {}).items():
        found[sid] = [lat, lon, "pin"]
    return found


def write_unplaced(stores, placed_ids) -> int:
    """List the live stores with no point, so each can be pinned by hand (Google Maps, then
    the coordinates into store_pins.csv). Returns how many."""
    import csv

    live = stores[stores["is_live"]]
    rows = live[~live["store_id"].isin(placed_ids)]
    with open(UNPLACED_FILE, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["store_id", "banner", "store_name", "city", "address", "lat", "lon"])
        for r in rows.itertuples(index=False):
            w.writerow(
                [
                    r.store_id,
                    r.banner or "",
                    r.store_name or "",
                    r.city or "",
                    r.address or "",
                    "",
                    "",
                ]
            )
    return len(rows)


def assign(points: dict, stores, hoods_doc: dict) -> tuple[dict, dict]:
    """Attach each point to the neighbourhood polygon of its own town that holds it."""
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree

    feats = hoods_doc["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    tree = STRtree(geoms)
    town_of = dict(zip(stores["store_id"], stores["city"], strict=False))
    result: dict[str, int | None] = {}
    for sid, (lat, lon, _) in points.items():
        pt = Point(lon, lat)
        hood = None
        for idx in tree.query(pt, predicate="intersects"):
            settlement = feats[int(idx)]["properties"].get("settlement", "")
            if _same_town(settlement, town_of.get(sid, "")):
                hood = int(idx)
                break
        result[sid] = hood
    # Every neighbourhood of the country, so the maps can outline all of Israel; the ones that
    # hold a store are the ones that get prices.
    out = [
        {
            "type": "Feature",
            "properties": {
                "id": idx,
                "name": f["properties"].get("name", ""),
                "settlement": f["properties"].get("settlement", ""),
            },
            "geometry": f["geometry"],
        }
        for idx, f in enumerate(feats)
    ]
    return result, {"type": "FeatureCollection", "features": out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hoods", help="neighbourhoods.geojson from nadlan_prices/sources")
    parser.add_argument(
        "--limit", type=int, default=None, help="at most this many new addresses this run"
    )
    args = parser.parse_args()

    stores = D.stores_df()
    asker = SL.Nominatim(limit=10**9)
    started = time.time()
    pins = load_pins()
    points = locate(stores, asker, args.limit, pins)
    print(
        f"geocoded {len(points)} stores in {time.time() - started:.0f}s ({len(pins)} hand-placed)",
        flush=True,
    )
    unplaced = write_unplaced(stores, set(points))
    print(f"{unplaced} live stores still need a pin: {UNPLACED_FILE}", flush=True)

    with open(args.hoods, encoding="utf-8") as f:
        hoods_doc = json.load(f)
    hood_of, hoods_out = assign(points, stores, hoods_doc)
    placed = sum(1 for v in hood_of.values() if v is not None)
    print(f"neighbourhood found for {placed} of {len(points)} geocoded stores", flush=True)

    store_points = {sid: [p[0], p[1], hood_of.get(sid)] for sid, p in points.items()}
    with open(POINTS_FILE, "w", encoding="utf-8") as f:
        json.dump(store_points, f, ensure_ascii=False)
    with open(HOODS_FILE, "w", encoding="utf-8") as f:
        json.dump(hoods_out, f, ensure_ascii=False)
    print(f"wrote {POINTS_FILE} and {HOODS_FILE}", flush=True)


if __name__ == "__main__":
    main()
