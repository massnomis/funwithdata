"""Basket builder: price a shopping list at every store, and the best two-store split."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..bridge import data as D
from ..bridge import produce as P
from ..cache import MISS, TTLCache, key_for
from ..errors import upstream
from ..frames import records
from ..logic import hoods, towns

router = APIRouter(prefix="/api", tags=["basket"])
MAX_ITEMS = 60
# Basket answers are priced from the data layer; the same list is served from here for ten minutes.
CACHE = TTLCache(maxsize=256, ttl=600.0)
DIRECTORY_COLUMNS = ["store_id", "lat", "lon", "dot_lat", "dot_lon", "area_id", "city_en", "address", "city"]
AREA_COLUMNS = [
    "store_id",
    "banner",
    "store_name",
    "city_en",
    "address",
    "city",
    "est_total",
    "carried",
    "missing",
    "area_id",
    "lat",
    "lon",
    "dot_lat",
    "dot_lon",
]


class BasketItem(BaseModel):
    kind: str = Field(pattern="^(product|produce)$")
    label: str = Field(min_length=1, max_length=120)
    qty: float = Field(default=1, gt=0, le=50)
    barcodes: list[int] = Field(default_factory=list, max_length=10)
    key: str | None = Field(default=None, max_length=60)


class BasketRequest(BaseModel):
    items: list[BasketItem] = Field(min_length=1, max_length=MAX_ITEMS)
    # An area (town) id from the map. When set, the response lists that area's stores too.
    area: str | None = Field(default=None, max_length=40)
    # A neighbourhood id (from the map of that area). Its stores are listed too.
    hood: int | None = Field(default=None, ge=0)


def _with_directory(stores):
    """The compared stores with their map position and area, from the store directory."""
    if stores.empty:
        return stores
    directory = D.stores_df()[DIRECTORY_COLUMNS].drop_duplicates("store_id")
    directory = directory.drop(
        columns=[c for c in directory.columns if c in stores.columns and c != "store_id"]
    )
    return stores.merge(directory, on="store_id", how="left")


@router.post("/basket")
def basket(req: BasketRequest) -> dict:
    key = key_for(req.model_dump())
    cached = CACHE.get(key)
    if cached is not MISS:
        return cached
    result = _price_basket(req)
    CACHE.set(key, result)
    return result


def _price_basket(req: BasketRequest) -> dict:
    products = [i for i in req.items if i.kind == "product"]
    for item in products:
        if not item.barcodes:
            raise HTTPException(status_code=400, detail=f"'{item.label}' has no barcode.")
    with upstream():
        barcodes = sorted({bc for item in products for bc in item.barcodes})
        prices = D.many_product_prices(barcodes)
        produce_std = P.main_basis(P.standard())
        payload = [
            {
                "id": idx,
                "label": item.label,
                "qty": item.qty,
                "kind": item.kind,
                "barcodes": item.barcodes,
                "key": item.key,
            }
            for idx, item in enumerate(req.items)
        ]
        res = D.compute_basket(payload, prices, produce_std)
        # Cheapest headlines only among stores carrying most of the basket
        # (three quarters, stepping down to half), as in Supermarket Explorer.
        ranked = towns.ranked_stores(res.stores, res.n_items) if not res.stores.empty else res.stores
        banners = D.banner_baskets(ranked, res.typical_total)
        pairs = D.best_store_pairs(res, ranked)
    # Town/hood summaries count every compared store but headline the cheapest
    # eligible one; the ranked list itself holds eligible stores only.
    stores = res.stores.sort_values("est_total") if not res.stores.empty else res.stores
    if not stores.empty:
        stores = _with_directory(stores)
        hood_of = hoods.store_hoods()
        stores["hood"] = stores["store_id"].map(lambda sid: hood_of.get(sid))
    ranked = towns.ranked_stores(stores, res.n_items) if not stores.empty else stores
    # Every compared store with a mapped area, so the map can show each town's cheapest store.
    areas = towns.area_summary(stores, res.n_items)
    picked = towns.area_stores(stores, req.area, n_items=res.n_items) if req.area else stores.iloc[0:0]
    names = hoods.hood_names()
    hood_rows = (
        towns.hood_summary(stores, req.area, names, res.n_items) if req.area else stores.iloc[0:0]
    )
    country_hoods = towns.hood_summary(stores, None, names, res.n_items)
    in_hood = (
        towns.hood_stores(stores, req.area, req.hood, n_items=res.n_items)
        if req.area and req.hood is not None
        else stores.iloc[0:0]
    )
    return {
        "items": records(res.items),
        "typical_total": round(float(res.typical_total), 2),
        "missing_barcodes": [bc for bc in barcodes if bc not in prices],
        "stores": records(ranked.head(20)),
        "banners": records(banners),
        "pairs": records(pairs.head(10)),
        "areas": records(areas),
        "area": req.area,
        "area_stores": records(picked, AREA_COLUMNS),
        "hoods": records(hood_rows),
        "all_hoods": records(country_hoods),
        "hood": req.hood,
        "hood_stores": records(in_hood, AREA_COLUMNS),
    }
