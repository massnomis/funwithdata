"""Places a shopper can pick: towns and neighbourhoods, and filtering rows by one."""

from __future__ import annotations

import re

import pandas as pd


def bbox(geometry: dict) -> list[float]:
    """[west, south, east, north] of a Polygon or MultiPolygon."""
    polygons = (
        [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    )
    points = [pt for polygon in polygons for ring in polygon for pt in ring]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [round(min(xs), 5), round(min(ys), 5), round(max(xs), 5), round(max(ys), 5)]


def _key(name: str) -> str:
    """A town name without its hyphens and dashes, which the two sources write differently."""
    return " ".join(re.sub(r"[-\u05be\u2010-\u2015]", " ", name).split())


def _area_of(stores: pd.DataFrame) -> dict[str, str]:
    if stores.empty or "area_id" not in stores.columns:
        return {}
    return {
        sid: a
        for sid, a in zip(stores["store_id"], stores["area_id"], strict=False)
        if isinstance(a, str) and a
    }


def build_places(
    stores: pd.DataFrame, areas: list[dict], hoods: list[dict], hood_of: dict[str, int]
) -> list[dict]:
    """Every town and neighbourhood with its bounds and number of live stores placed in it."""
    live = stores[stores["is_live"]] if "is_live" in stores.columns else stores
    area_of = _area_of(live)
    town_stores: dict[str, int] = {}
    for area in area_of.values():
        town_stores[area] = town_stores.get(area, 0) + 1
    hood_stores: dict[int, list[str]] = {}
    for sid, hood in hood_of.items():
        if sid in area_of:
            hood_stores.setdefault(int(hood), []).append(sid)

    out: list[dict] = []
    english: dict[str, str] = {}
    for f in areas:
        p = f["properties"]
        english[_key(p.get("name_he", ""))] = p.get("name_en", "")
        out.append(
            {
                "kind": "town",
                "area_id": p["area_id"],
                "hood": None,
                "name": p.get("name_en") or p.get("name_he", ""),
                "name_he": p.get("name_he", ""),
                "town": "",
                "town_en": "",
                "stores": town_stores.get(p["area_id"], 0),
                # Core-served areas carry their bbox; walking every vertex
                # of an unsimplified boundary per request is the slow path.
                "bbox": p["bbox"]
                if isinstance(p.get("bbox"), list) and len(p["bbox"]) == 4
                else bbox(f["geometry"]),
            }
        )
    for f in hoods:
        p = f["properties"]
        ids = hood_stores.get(int(p["id"]), [])
        town = p.get("settlement", "")
        out.append(
            {
                "kind": "hood",
                "area_id": area_of[ids[0]] if ids else None,
                "hood": int(p["id"]),
                "name": p.get("name", ""),
                "name_he": p.get("name", ""),
                "town": town,
                "town_en": english.get(_key(town), ""),
                "stores": len(ids),
                "bbox": bbox(f["geometry"]),
            }
        )
    return out


def filter_by_place(
    rows: pd.DataFrame,
    stores: pd.DataFrame,
    area: str | None,
    hood: int | None,
    hood_of: dict[str, int],
) -> pd.DataFrame:
    """The rows whose store_id is in the town `area` and/or the neighbourhood `hood`."""
    if area:
        area_of = _area_of(stores)
        rows = rows[rows["store_id"].map(lambda sid: area_of.get(sid) == area).astype(bool)]
    if hood is not None:
        rows = rows[rows["store_id"].map(lambda sid: hood_of.get(sid) == hood).astype(bool)]
    return rows
