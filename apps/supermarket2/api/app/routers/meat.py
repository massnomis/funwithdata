"""Meat and cheese per kilo, banner by banner."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, Query

from ..bridge import data as D
from ..bridge import meat_cheese as MC
from ..errors import bi, upstream
from ..frames import records
from ..logic.meat_search import PagedSearch
from ..refresh import Keeper

router = APIRouter(prefix="/api", tags=["meat"])
log = logging.getLogger(__name__)


if hasattr(D, "raw_search_items"):  # MC.load calls it through the module, so this covers both
    D.raw_search_items = PagedSearch(
        lambda term, **page: D.client().search(term, **page),
        D.raw_search_items,
        lambda: tuple(
            term for spec in getattr(MC, "AISLES", {}).values() for term in spec["search"]
        ),
    )


def _failed(barcode: int) -> bool:
    """Fetch one product's prices (into the data layer's cache). True only for a failure that may pass:
    a barcode the upstream does not have stays missing, and does not make the answer incomplete."""
    from osm_client import OSMError, OSMNotFound  # type: ignore[import-not-found]

    try:
        D.product_prices(barcode)
    except OSMNotFound:
        return False
    except OSMError as err:
        log.warning("prices for %s failed: %s", barcode, err)
        return True
    return False


def _build(aisle: str) -> tuple[dict, bool]:
    """(the answer, whether some products could not be priced)."""
    spec = MC.AISLES[aisle]
    # The searches are the same calls MC.load makes one after another; making them side by side
    # first only fills the search's cache. They are most of a cold build. Each word reads its pages
    # in order, so this is two upstream calls at a time.
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(D.raw_search_items, spec["search"]))
    wanted = list(MC.find_products(spec["search"], spec["match"], spec["exclude"]))
    with ThreadPoolExecutor(6) as pool:
        partial = sum(pool.map(_failed, wanted)) > 0.1 * len(wanted)
    # The same one-in-ten allowance for search rows the upstream would not give.
    lost_rows = getattr(D.raw_search_items, "lost", lambda term: 0)
    lost = sum(map(lost_rows, spec["search"]))
    if lost:
        got = sum(len(D.raw_search_items(term)) for term in spec["search"])
        log.warning("%s: %d search rows missing, %d read", aisle, lost, got)
        partial = partial or lost > 0.1 * (lost + got)
    rows, products = MC.load(aisle)
    stores_meta = D.stores_df().drop_duplicates("store_id") if not rows.empty else None
    aisles = [{"key": k, "label": v["label"]} for k, v in MC.AISLES.items()]
    if rows.empty:
        return {
            "aisle": aisle,
            "aisles": aisles,
            "products_count": 0,
            "banners": [],
            "products": [],
            "towns": [],
        }, partial
    idx = MC.banner_index(rows)
    stores = MC.store_index(rows).merge(
        stores_meta[["store_id", "city_en", "lat", "lon"]], on="store_id", how="left"
    )
    towns = (
        stores.dropna(subset=["lat", "lon"])
        .groupby("city_en", dropna=True)
        .agg(
            vs=("vs_typical", "mean"),
            stores=("store_id", "nunique"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
        )
        .reset_index()
        .sort_values("stores", ascending=False)
    )
    return {
        "aisle": aisle,
        "aisles": aisles,
        "products_count": int(len(products)),
        "min_products": MC.MIN_PRODUCTS,
        "banners": records(idx),
        "products": records(products.head(500)),
        "towns": records(towns.head(400)),
    }, partial


# Building an aisle takes a minute or more from cold, so the answer is kept and rebuilt behind the
# reader. Set SUPERMARKETS2_CACHE_DIR to a folder of this app's own to keep it across restarts.
_DIR = os.environ.get("SUPERMARKETS2_CACHE_DIR", "").strip()
# The upstream can answer 504 on the big searches for hours. The page dates what it shows, so keep
# the last complete answer for three days rather than turning a bad day into an error.
KEEPER = Keeper(_build, max_stale=72 * 3600, directory=os.path.join(_DIR, "meat") if _DIR else None)


def warm() -> None:
    """Build every aisle once, so the first visitor does not wait."""
    for aisle in MC.AISLES:
        try:
            KEEPER.get(aisle)
        except Exception as err:
            log.warning("warming %s failed (%s: %s)", aisle, type(err).__name__, err)


@router.get("/meat")
def meat(aisle: str = Query("beef")) -> dict:
    if aisle not in MC.AISLES:
        raise HTTPException(
            status_code=400,
            detail=bi(
                f"Unknown aisle. Use one of: {', '.join(MC.AISLES)}.",
                f"מעבר לא ידוע. השתמשו באחד מאלה: {', '.join(MC.AISLES)}.",
            ),
        )
    with upstream():
        return KEEPER.get(aisle)
