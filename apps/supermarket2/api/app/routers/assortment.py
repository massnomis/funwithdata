"""Who sells what: banner and store profiles across the catalogue and produce."""

from __future__ import annotations

from fastapi import APIRouter, Query

from ..bridge import assortment as A
from ..bridge import data as D
from ..errors import upstream
from ..frames import records
from .products import _catalogue_as_of

router = APIRouter(prefix="/api", tags=["assortment"])


@router.get("/assortment")
def assortment(store_limit: int = Query(300, ge=1, le=2000)) -> dict:
    with upstream():
        a = A.load()
    if a.empty:
        return {
            "ready": False,
            "message": "The product catalogue and produce prices are still being built. Try again later.",
        }

    ranked = a.banners[a.banners["ranked"]]
    tiers = {t: int((ranked["tier"] == t).sum()) for t in A.TIERS}
    lines = A.differences(a.banners, a.aisles, a.stores)

    # Banner-by-aisle grid: level per cell, with the aisle order from the module.
    aisles = a.aisles[a.aisles["banner"].isin(ranked["banner"])]
    order = (
        aisles.drop_duplicates("aisle").sort_values("order")["aisle"].tolist()
        if not aisles.empty
        else []
    )
    grid = []
    for banner, group in aisles.groupby("banner"):
        cells = {row["aisle"]: row["level"] for row in records(group, ["aisle", "level"])}
        grid.append({"banner": banner, "cells": cells})

    coords = D.stores_df()[["store_id", "lat", "lon", "dot_lat", "dot_lon"]].drop_duplicates(
        "store_id"
    )
    store_map = a.stores.drop_duplicates("store_id").merge(coords, on="store_id", how="left")
    return {
        "ready": True,
        # Price levels rest on the collected catalogue, so they carry
        # its build time; null when unknown, never a guessed date.
        "prices_as_of": _catalogue_as_of(),
        "map": records(
            store_map,
            [
                "store_id",
                "banner",
                "store_name",
                "tier",
                "level",
                "dot_lat",
                "dot_lon",
                "lat",
                "lon",
            ],
        ),
        "items_compared": int(a.inputs.items["item_id"].nunique())
        if "item_id" in a.inputs.items
        else None,
        "banners_profiled": int(len(ranked)),
        "stores_profiled": int(len(a.stores)),
        "min_profile_stores": A.MIN_PROFILE_STORES,
        "tiers": tiers,
        "tier_rules": {"discount_at": A.DISCOUNT_AT, "premium_at": A.PREMIUM_AT},
        "has_store_prices": bool(a.has_store_prices),
        "differences": lines,
        "banners": records(
            a.banners.sort_values("level"),
            [
                "banner",
                "brand",
                "stores",
                "sold",
                "breadth",
                "level",
                "tier",
                "range",
                "strong",
                "thin",
                "cheap_aisles",
                "dear_aisles",
                "ranked",
                "summary",
            ],
        ),
        "aisles": order,
        "grid": grid,
        "stores": records(
            a.stores.sort_values(["banner", "store_name"]).head(store_limit),
            [
                "store_id",
                "banner",
                "store_name",
                "city_en",
                "level",
                "vs_banner",
                "tier",
                "summary",
            ],
        ),
    }
