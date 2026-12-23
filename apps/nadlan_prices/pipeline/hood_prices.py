"""Neighbourhood price per m² for all of Israel, from over.org.il's price-map tiles.

    python -m pipeline.hood_prices            # apartments, last 12 months
    python -m pipeline.hood_prices --years 3

Source: GET https://www.over.org.il/api/deals/price-map/hood/12/{x}/{y}.geojson
        ?kind=apt&years=N
over.org.il serves the neighbourhood level at zoom 12 only. Each feature is one
neighbourhood polygon with its name ("שכונה, יישוב"), the number of deals in the period
(n), the median price per m² (med, null when there were too few), the deals in the period
before (n0) and the percent change (chg, left out when either period is thin).

The walk asks only for the z12 tiles that overlap a municipality in
sources/municipalities.geojson, about a few hundred, one a second. A neighbourhood that
crosses a tile edge comes back in each tile, so features are merged by id.

Output: history_data/hood_prices_{N}y.geojson.gz, plus a small coverage summary inside the
file's "meta" member.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from datetime import UTC, datetime
from pathlib import Path

from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from .overapi import Client

ROOT = Path(__file__).resolve().parents[1]
MUNICIPALITIES = ROOT / "sources" / "municipalities.geojson"
OUT_DIR = ROOT / "history_data"
ZOOM = 12
REQUEST_INTERVAL = 1.0


def tile_xy(lon: float, lat: float, z: int = ZOOM) -> tuple[int, int]:
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    rad = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(rad)) / math.pi) / 2.0 * n)
    return x, y


def tiles_for_bounds(bounds_list, z: int = ZOOM) -> list[tuple[int, int]]:
    """Every z tile that overlaps any (minLon, minLat, maxLon, maxLat) box, sorted."""
    tiles = set()
    for x0, y0, x1, y1 in bounds_list:
        tx0, ty1 = tile_xy(x0, y0, z)
        tx1, ty0 = tile_xy(x1, y1, z)
        for x in range(tx0, tx1 + 1):
            for y in range(ty0, ty1 + 1):
                tiles.add((x, y))
    return sorted(tiles)


def municipality_bounds(path: Path = MUNICIPALITIES) -> list[tuple[float, float, float, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [shape(f["geometry"]).bounds for f in data["features"] if f.get("geometry")]


def merge(features: list[dict]) -> list[dict]:
    """One feature per neighbourhood id, its tile pieces joined and lightly simplified."""
    groups: dict[str, list[dict]] = {}
    for f in features:
        key = str(f.get("id") or (f.get("properties") or {}).get("id"))
        groups.setdefault(key, []).append(f)
    out = []
    for key, parts in groups.items():
        geom = unary_union([shape(p["geometry"]) for p in parts if p.get("geometry")])
        geom = geom.simplify(0.00005, preserve_topology=True)
        props = dict(parts[0].get("properties") or {})
        name = str(props.get("name") or "")
        hood, _, town = name.rpartition(", ")
        out.append(
            {
                "type": "Feature",
                "id": key,
                "properties": {
                    "id": key,
                    "name": name,
                    "hood": hood or name,
                    "town": town if hood else "",
                    "n": props.get("n"),
                    "med": props.get("med"),
                    "n0": props.get("n0"),
                    "chg": props.get("chg"),
                },
                "geometry": mapping(geom),
            }
        )
    return sorted(out, key=lambda f: f["properties"]["name"])


def build(
    years: int = 1, client: Client | None = None, tiles=None, out_dir: Path = OUT_DIR
) -> dict:
    client = client or Client(interval=REQUEST_INTERVAL)
    tiles = tiles if tiles is not None else tiles_for_bounds(municipality_bounds())
    raw = []
    for x, y in tiles:
        page = client.get_json(
            f"/api/deals/price-map/hood/{ZOOM}/{x}/{y}.geojson", {"kind": "apt", "years": years}
        )
        raw.extend((page or {}).get("features") or [])
    features = merge(raw)
    priced = sum(1 for f in features if f["properties"]["med"] is not None)
    meta = {
        "source": "https://www.over.org.il/api/deals/price-map/hood",
        "kind": "apt",
        "years": years,
        "tiles": len(tiles),
        "neighbourhoods": len(features),
        "with_median": priced,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_dir / f"hood_prices_{years}y.geojson.gz", "wt", encoding="utf-8") as f:
        json.dump(
            {"type": "FeatureCollection", "meta": meta, "features": features}, f, ensure_ascii=False
        )
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, default=1)
    print(json.dumps(build(parser.parse_args().years), ensure_ascii=False, indent=2))
