"""Map data: town and neighbourhood outlines, store points and area counts."""

from __future__ import annotations

import json
import os
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..bridge import config
from ..bridge import data as D
from ..errors import upstream
from ..logic import hoods, places
from ..logic.stores import filter_stores, in_place, live_stores

router = APIRouter(prefix="/api", tags=["maps"])


@router.get("/geo/areas")
def areas_geojson() -> FileResponse:
    path = config.AREAS_FILE
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Area outlines are not in the data checkout.")
    return FileResponse(
        path, media_type="application/geo+json", headers={"Cache-Control": "public, max-age=86400"}
    )


def _point(row: Any) -> list[float] | None:
    lat = row.get("dot_lat")
    lon = row.get("dot_lon")
    if lat is None or lat != lat or lon is None or lon != lon:  # NaN check
        lat, lon = row.get("lat"), row.get("lon")
    if lat is None or lat != lat or lon is None or lon != lon:
        return None
    return [round(float(lat), 5), round(float(lon), 5)]


def _text(row: Any, key: str) -> str | None:
    """A feed text field, or None when the feed gives nothing usable.

    Blank stays blank in the directory, but on the map a missing address
    or town must read as unknown, never as an empty string a client
    might join into a made-up-looking address."""
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


@router.get("/map/stores")
def map_stores(
    town: str | None = None,
    brand: str | None = None,
    q: str | None = None,
    area: str | None = None,
    hood: int | None = None,
) -> dict:
    with upstream():
        all_stores = D.stores_df()
        stores = in_place(
            filter_stores(live_stores(all_stores), town, brand, q), all_stores, area, hood
        )
    # The geocoded street address, where there is one, beats the feed's
    # town-level dot (the same rule the deals map already used; this map
    # ignored the geocoded points, so every pin sat on a fanned-out
    # town-centre dot even for stores whose street was known).
    positions = hoods.store_positions() if getattr(config, "CACHE_DIR", "") else {}
    points = []
    unplaced = 0
    for _, row in stores.iterrows():
        street = positions.get(row["store_id"])
        xy = [round(float(street[0]), 5), round(float(street[1]), 5)] if street else _point(row)
        if not xy:
            # No town the app can place: counted, never pinned at a guess.
            unplaced += 1
            continue
        points.append(
            {
                "id": row["store_id"],
                "lat": xy[0],
                "lon": xy[1],
                "banner": row["banner"],
                "brand": row["brand"],
                "store_name": _text(row, "store_name"),
                # The chain feed's own address and town, as given. Either
                # may be null; clients show that as unknown.
                "address": _text(row, "address"),
                "city": _text(row, "city"),
                "city_en": _text(row, "city_en"),
                "area_id": _text(row, "area_id"),
                # "street": geocoded from the street address.
                # "town": only the town is known; the dot is fanned out
                # around the town centre and is not the shop's spot.
                "pin": "street" if street else "town",
            }
        )
    return {"count": len(points), "unplaced": unplaced, "points": points}


@router.get("/map/areas")
def map_areas(
    town: str | None = None,
    brand: str | None = None,
    q: str | None = None,
    area: str | None = None,
    hood: int | None = None,
) -> dict:
    with upstream():
        all_stores = D.stores_df()
        stores = in_place(
            filter_stores(live_stores(all_stores), town, brand, q), all_stores, area, hood
        )
    areas = []
    if not stores.empty:
        for area_id, n in stores.groupby("area_id").size().items():
            if isinstance(area_id, str) and area_id:  # missing areas are NaN, not strings
                areas.append({"area_id": area_id, "stores": int(n)})
    return {"max": max((a["stores"] for a in areas), default=0), "areas": areas}


def _area_features() -> list[dict]:
    path = getattr(config, "AREAS_FILE", "")
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)["features"]


@router.get("/places")
def places_list() -> dict:
    """Towns and neighbourhoods for the location picker."""
    with upstream():
        stores = D.stores_df()
    hood_of = hoods.store_hoods() if getattr(config, "CACHE_DIR", "") else {}
    features = hoods.hood_features() if getattr(config, "CACHE_DIR", "") else []
    return {"places": places.build_places(stores, _area_features(), features, hood_of)}


@router.get("/geo/hoods")
def hoods_geojson() -> dict:
    """Neighbourhood outlines of the stores that have one, for the map of a chosen town.

    When the outlines file is not on this server the answer is an empty
    collection with ``available: false``, not an error: the town outlines
    and store points still work, and the page can say plainly that
    neighbourhood shapes are missing instead of showing a broken map.
    Restoring the file is a data/ops step, not something this route hides.
    """
    doc = hoods.hood_outlines()
    if doc is None:
        return {"type": "FeatureCollection", "features": [], "available": False}
    return {**doc, "available": True}
