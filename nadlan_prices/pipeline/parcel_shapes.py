"""Fetch every parcel shape in one settlement from the national parcel layer, in bulk.

    python -m pipeline.parcel_shapes 5000        # Tel Aviv-Yafo
    python -m pipeline.parcel_shapes 3000 7000   # several towns, one after another

Why: pipeline.parcels asks for one parcel at a time and gets a shape back for only a few
hundred of Tel Aviv's 21,602 parcels. The Survey of Israel's parcel layer (about 1.09
million parcels, "חלקות" from the Israel Mapping Center on data.gov.il) is served by
over.org.il as an open table, append_shape_ff3176b1, with a bounding-box query:

    GET https://www.over.org.il/api/tables/append_shape_ff3176b1/features
        ?bbox=minLon,minLat,maxLon,maxLat&columns=...&limit=&offset=

The layer has no settlement filter, so this walks a grid of small boxes outward from the
town centre (history_data/localities.csv), keeps the parcels whose LOCALITY_I is the
settlement code, and stops spreading once MAX_GAP boxes in a row hold none of the town's
parcels (one empty box is allowed, for a park, a highway or the sea front).

Output, resumable (a rerun skips boxes already fetched):
- .cache/parcel_shapes/{code}.jsonl        one line per parcel: gush, suffix, chelka,
                                           legal_area, geometry (GeoJSON, WGS84)
- .cache/parcel_shapes/{code}.cells.jsonl  one line per box fetched, with its parcel count
- .cache/parcel_shapes/{code}.done.json     written once the walk has covered the whole town,
                                           so later steps know a missing parcel is missing
                                           from the layer, not still to be fetched

The layer allows about 30 requests a minute, so the client waits REQUEST_INTERVAL seconds
between requests. Credit: המרכז למיפוי ישראל, via over.org.il.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import pandas as pd

from . import fetch as F
from .overapi import Client

TABLE_PATH = "/api/tables/append_shape_ff3176b1/features"
COLUMNS = "GUSH_NUM,GUSH_SUFFI,PARCEL,LEGAL_AREA,LOCALITY_I"
CELL = 0.01  # degrees, about 1.1 km north-south and 0.95 km east-west
PAGE = 500
REQUEST_INTERVAL = 2.2  # about 27 a minute, under the layer's 30 a minute
MAX_GAP = 1
MAX_CELLS = 900  # Jerusalem, the largest town, needs about 200
OUT_DIR = F.CACHE / "parcel_shapes"
ROOT = Path(__file__).resolve().parents[1]
LOCALITIES = ROOT / "history_data" / "localities.csv"


def town_centre(code: str, localities: Path = LOCALITIES) -> tuple[float, float]:
    frame = pd.read_csv(localities, dtype={"settlement_code": str})
    row = frame[frame["settlement_code"].eq(str(code))]
    if row.empty or pd.isna(row.iloc[0]["lat"]):
        raise SystemExit(f"no centre point for settlement {code} in {localities.name}")
    return float(row.iloc[0]["lat"]), float(row.iloc[0]["lon"])


def cell_of(lat: float, lon: float) -> tuple[int, int]:
    return int(lon // CELL), int(lat // CELL)


def cell_bbox(cell: tuple[int, int]) -> str:
    i, j = cell
    return f"{i * CELL:.5f},{j * CELL:.5f},{(i + 1) * CELL:.5f},{(j + 1) * CELL:.5f}"


def _round(coords):
    if isinstance(coords, (int, float)):
        return round(coords, 6)
    return [_round(c) for c in coords]


def _keep(feature: dict, code: str) -> dict | None:
    props = feature.get("properties") or {}
    if str(props.get("LOCALITY_I", "")).strip() != str(code):
        return None
    geometry = feature.get("geometry")
    if not geometry or not props.get("GUSH_NUM") or not props.get("PARCEL"):
        return None
    try:
        area = float(props.get("LEGAL_AREA"))
    except (TypeError, ValueError):
        area = None
    return {
        "gush": str(int(float(props["GUSH_NUM"]))),
        "suffix": str(int(float(props.get("GUSH_SUFFI") or 0))),
        "chelka": str(int(float(props["PARCEL"]))),
        "legal_area": area,
        "geometry": {"type": geometry["type"], "coordinates": _round(geometry["coordinates"])},
    }


def fetch_cell(client: Client, cell: tuple[int, int], code: str) -> list[dict]:
    """Every parcel of the settlement that touches one box, across all pages."""
    kept, offset = [], 0
    while True:
        page = client.get_json(
            TABLE_PATH,
            {"bbox": cell_bbox(cell), "columns": COLUMNS, "limit": PAGE, "offset": offset},
        )
        features = (page or {}).get("features") or []
        kept.extend(k for f in features if (k := _keep(f, code)))
        if not (page or {}).get("exceededTransferLimit") or not features:
            return kept
        offset += len(features)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written last line from an interrupted run
    return rows


def crawl(code: str, client: Client | None = None, out_dir: Path = OUT_DIR, centre=None) -> dict:
    client = client or Client(interval=REQUEST_INTERVAL)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes_path = out_dir / f"{code}.jsonl"
    cells_path = out_dir / f"{code}.cells.jsonl"
    done = {tuple(r["cell"]): r["parcels"] for r in _read_jsonl(cells_path)}
    seen = {(r["gush"], r["suffix"], r["chelka"]) for r in _read_jsonl(shapes_path)}

    lat, lon = centre or town_centre(code)
    ci, cj = cell_of(lat, lon)
    queue = deque(((ci + di, cj + dj), 0) for di in (-1, 0, 1) for dj in (-1, 0, 1))
    queued = {cell for cell, _ in queue}
    fetched = 0
    while queue and len(queued) <= MAX_CELLS:
        cell, gap = queue.popleft()
        if cell in done:
            count = done[cell]
        else:
            parcels = fetch_cell(client, cell, code)
            fresh = [p for p in parcels if (p["gush"], p["suffix"], p["chelka"]) not in seen]
            with shapes_path.open("a", encoding="utf-8") as f:
                for p in fresh:
                    seen.add((p["gush"], p["suffix"], p["chelka"]))
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            count = len(parcels)
            with cells_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"cell": list(cell), "parcels": count}) + "\n")
            done[cell] = count
            fetched += 1
        gap = 0 if count else gap + 1
        if gap <= MAX_GAP:
            i, j = cell
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if n not in queued:
                    queued.add(n)
                    queue.append((n, gap))
    summary = {
        "settlement_code": code,
        "cells_fetched_this_run": fetched,
        "cells_total": len(done),
        "parcels": len(seen),
        "stopped_at_cap": bool(queue),
    }
    marker = out_dir / f"{code}.done.json"
    if not queue:
        marker.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    elif marker.exists():
        marker.unlink()
    return summary


def crawl_complete(code: str, out_dir: Path = OUT_DIR) -> bool:
    """True once a walk of the town finished without hitting MAX_CELLS."""
    return (out_dir / f"{code}.done.json").exists()


def shapes_by_parcel(code: str, out_dir: Path = OUT_DIR) -> dict[tuple[str, str], dict]:
    """(gush, chelka) -> {geometry, legal_area}. Deals carry no gush suffix, so suffix 0 wins."""
    best: dict[tuple[str, str], dict] = {}
    for r in _read_jsonl(out_dir / f"{code}.jsonl"):
        key = (r["gush"], r["chelka"])
        if key not in best or (r["suffix"] == "0" and best[key]["suffix"] != "0"):
            best[key] = r
    return best


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m pipeline.parcel_shapes <settlement_code> [...]")
    for c in sys.argv[1:]:
        print(json.dumps(crawl(c), ensure_ascii=False))
