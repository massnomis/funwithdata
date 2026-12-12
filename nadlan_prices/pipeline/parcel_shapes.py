"""Fetch every parcel shape in one settlement from the national parcel layer, in bulk.

    python -m pipeline.parcel_shapes 5000        # Tel Aviv-Yafo
    python -m pipeline.parcel_shapes 3000 7000   # several towns, one after another
    python -m pipeline.parcel_shapes --others 5000  # other-town parcels for boxes walked before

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
- .cache/parcel_shapes/{code}.others.jsonl  parcels in the same boxes that the layer files under
                                           another LOCALITY_I (a neighbouring town, or none).
                                           parcel_deals uses them for a town's sales whose
                                           parcel the layer files elsewhere.
- .cache/parcel_shapes/{code}.others_cells.jsonl  boxes whose other-town parcels are saved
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
    return _parse(feature)


def _other(feature: dict, code: str) -> dict | None:
    """A parcel in the box that the layer files under another locality (or none)."""
    props = feature.get("properties") or {}
    locality = str(props.get("LOCALITY_I") or "").strip()
    if locality == str(code):
        return None
    parsed = _parse(feature)
    if parsed:
        parsed["locality"] = locality
    return parsed


def _parse(feature: dict) -> dict | None:
    props = feature.get("properties") or {}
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


def fetch_cell_all(client: Client, cell: tuple[int, int], code: str) -> tuple[list, list]:
    """(the settlement's parcels, other parcels) that touch one box, across all pages."""
    kept, others, offset = [], [], 0
    while True:
        page = client.get_json(
            TABLE_PATH,
            {"bbox": cell_bbox(cell), "columns": COLUMNS, "limit": PAGE, "offset": offset},
        )
        features = (page or {}).get("features") or []
        kept.extend(k for f in features if (k := _keep(f, code)))
        others.extend(o for f in features if (o := _other(f, code)))
        if not (page or {}).get("exceededTransferLimit") or not features:
            return kept, others
        offset += len(features)


def fetch_cell(client: Client, cell: tuple[int, int], code: str) -> list[dict]:
    """Every parcel of the settlement that touches one box, across all pages."""
    return fetch_cell_all(client, cell, code)[0]


def _save_others(out_dir: Path, code: str, cell, others: list[dict], seen: set) -> None:
    with (out_dir / f"{code}.others.jsonl").open("a", encoding="utf-8") as f:
        for o in others:
            key = (o["gush"], o["suffix"], o["chelka"])
            if key not in seen:
                seen.add(key)
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    with (out_dir / f"{code}.others_cells.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cell": list(cell), "parcels": len(others)}) + "\n")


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
    seen_others = {
        (r["gush"], r["suffix"], r["chelka"]) for r in _read_jsonl(out_dir / f"{code}.others.jsonl")
    }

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
            parcels, others = fetch_cell_all(client, cell, code)
            _save_others(out_dir, code, cell, others, seen_others)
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


def collect_others(code: str, client: Client | None = None, out_dir: Path = OUT_DIR) -> dict:
    """Fetch the other-town parcels for boxes walked before others were saved.

    Walks only boxes already in {code}.cells.jsonl and skips those in
    {code}.others_cells.jsonl, so it is resumable and costs nothing for a town crawled
    with this version.
    """
    client = client or Client(interval=REQUEST_INTERVAL)
    cells = [tuple(r["cell"]) for r in _read_jsonl(out_dir / f"{code}.cells.jsonl")]
    have = {tuple(r["cell"]) for r in _read_jsonl(out_dir / f"{code}.others_cells.jsonl")}
    seen = {
        (r["gush"], r["suffix"], r["chelka"]) for r in _read_jsonl(out_dir / f"{code}.others.jsonl")
    }
    fetched = 0
    for cell in dict.fromkeys(cells):
        if cell in have:
            continue
        _, others = fetch_cell_all(client, cell, code)
        _save_others(out_dir, code, cell, others, seen)
        fetched += 1
    return {"settlement_code": code, "other_cells_fetched": fetched, "other_parcels": len(seen)}


def others_complete(code: str, out_dir: Path = OUT_DIR) -> bool:
    cells = {tuple(r["cell"]) for r in _read_jsonl(out_dir / f"{code}.cells.jsonl")}
    have = {tuple(r["cell"]) for r in _read_jsonl(out_dir / f"{code}.others_cells.jsonl")}
    return bool(cells) and cells <= have


def others_by_parcel(code: str, out_dir: Path = OUT_DIR) -> dict[tuple[str, str], dict]:
    """(gush, chelka) -> record for parcels near the town that the layer files elsewhere.

    A pair found more than once (other than as suffix variants of one parcel in one
    locality) is ambiguous and left out.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in _read_jsonl(out_dir / f"{code}.others.jsonl"):
        groups.setdefault((r["gush"], r["chelka"]), []).append(r)
    best = {}
    for key, rows in groups.items():
        if len({r.get("locality", "") for r in rows}) > 1:
            continue
        rows.sort(key=lambda r: r["suffix"] != "0")
        if sum(r["suffix"] == rows[0]["suffix"] for r in rows) > 1:
            continue
        best[key] = rows[0]
    return best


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
    args = sys.argv[1:]
    others_only = "--others" in args
    codes = [a for a in args if a != "--others"]
    if not codes:
        raise SystemExit(
            "usage: python -m pipeline.parcel_shapes [--others] <settlement_code> [...]"
        )
    for c in codes:
        print(json.dumps(collect_others(c) if others_only else crawl(c), ensure_ascii=False))
