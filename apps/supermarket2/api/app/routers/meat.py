"""Meat and cheese per kilo, banner by banner."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, Query

from ..bridge import data as D
from ..bridge import meat_cheese as MC
from ..errors import upstream
from ..frames import records
from ..logic.meat_search import PagedSearch
from ..refresh import Keeper, StaleAnswerError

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


def _search(term: str):
    """Read one search word into the cache. Returns the not-collected error instead of
    raising it, so one uncollected cut cannot block the cuts already collected."""
    from osm_client import OSMNotFound  # type: ignore[import-not-found]

    try:
        D.raw_search_items(term)
    except OSMNotFound as err:
        return err
    return None


def _source_at(terms, wanted) -> float | None:
    """Fetch time of the oldest saved answer this build used: the collected searches and each
    wanted product's cross-chain prices. The page's "prices as of" and the keeper's 72-hour
    limit measure from this, not from when the answer was assembled, so rebuilding from old
    saved prices cannot make them look new."""
    names = [D.search_cache_name(term) for term in terms]
    names += [f"xchain_{int(barcode)}.json" for barcode in wanted]
    times = [t for t in (D.source_fetched_at(name) for name in names) if t is not None]
    return min(times) if times else None


def _build(aisle: str) -> tuple[dict, bool, float | None]:
    """(the answer, whether some products could not be priced, oldest source fetch time)."""
    spec = MC.AISLES[aisle]
    # The searches are the same calls MC.load makes one after another; making them side by side
    # first only fills the search's cache. They are most of a cold build. Each word reads its pages
    # in order, so this is two upstream calls at a time.
    with ThreadPoolExecutor(2) as pool:
        errors = list(pool.map(_search, spec["search"]))
    collected = tuple(term for term, err in zip(spec["search"], errors, strict=True) if err is None)
    not_collected = [
        term for term, err in zip(spec["search"], errors, strict=True) if err is not None
    ]
    if not collected:
        # Nothing to serve: the whole-page not-collected state is the honest answer.
        raise next(err for err in errors if err is not None)
    if not_collected:
        log.warning("%s: not collected yet: %s", aisle, ", ".join(not_collected))
    wanted = list(MC.find_products(collected, spec["match"], spec["exclude"]))
    with ThreadPoolExecutor(6) as pool:
        partial = sum(pool.map(_failed, wanted)) > 0.1 * len(wanted)
    partial = partial or bool(not_collected)
    # The same one-in-ten allowance for search rows the upstream would not give.
    lost_rows = getattr(D.raw_search_items, "lost", lambda term: 0)
    lost = sum(map(lost_rows, collected))
    if lost:
        got = sum(len(D.raw_search_items(term)) for term in collected)
        log.warning("%s: %d search rows missing, %d read", aisle, lost, got)
        partial = partial or lost > 0.1 * (lost + got)
    rows, products = MC.load(aisle, collected)
    source_at = _source_at(collected, wanted)
    stores_meta = D.stores_df().drop_duplicates("store_id") if not rows.empty else None
    aisles = [{"key": k, "label": v["label"]} for k, v in MC.AISLES.items()]
    if rows.empty:
        return {
            "aisle": aisle,
            "aisles": aisles,
            "not_collected": not_collected,
            "products_count": 0,
            "banners": [],
            "products": [],
            "towns": [],
        }, partial, source_at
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
        "not_collected": not_collected,
        "products_count": int(len(products)),
        "min_products": MC.MIN_PRODUCTS,
        "banners": records(idx),
        "products": records(products.head(500)),
        "towns": records(towns.head(400)),
    }, partial, source_at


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
            status_code=400, detail=f"Unknown aisle. Use one of: {', '.join(MC.AISLES)}."
        )
    with upstream():
        try:
            answer = KEEPER.get(aisle)
            # generated_at already dates the answer by its oldest source fetch; name it for
            # what the visitor is told, so every price page reads the same field.
            return {**answer, "prices_as_of": answer.get("generated_at")}
        except StaleAnswerError as err:
            raise HTTPException(
                status_code=503,
                detail="Prices are too old to show: the saved prices have not been "
                "refreshed in over three days.",
            ) from err
