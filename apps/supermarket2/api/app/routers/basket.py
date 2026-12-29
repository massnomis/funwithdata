"""Basket builder: price a shopping list at every store, and the best two-store split."""

from __future__ import annotations

from datetime import UTC, datetime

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
# The priced core of a list (every store, town summaries, pairs) does not depend on
# which town or neighbourhood the visitor then picks, so it is cached by the list
# alone: tapping a town on the map reuses it instead of repricing every store.
CORE_CACHE = TTLCache(maxsize=64, ttl=600.0)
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
    frame = D.stores_df()
    directory = frame[[c for c in DIRECTORY_COLUMNS if c in frame.columns]].drop_duplicates("store_id")
    directory = directory.drop(
        columns=[c for c in directory.columns if c in stores.columns and c != "store_id"]
    )
    return stores.merge(directory, on="store_id", how="left")


def _stamp(value) -> float | None:
    """One collection time as epoch seconds, or None when it is not a time.
    Produce rows carry pandas timestamps or ISO strings; a missing update
    (NaT/None/blank) must stay unknown, never become now."""
    if value is None:
        return None
    try:
        stamp = float(value.timestamp())  # datetime / pandas Timestamp
    except Exception:
        try:
            text = str(value).strip()
            if not text or text in ("NaT", "nan", "None"):
                return None
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            stamp = parsed.timestamp()
        except Exception:
            return None
    return stamp if stamp == stamp and stamp > 0 else None  # NaT -> nan


def _prices_as_of(barcodes: list[int], produce_std=None, produce_keys=()) -> tuple[str | None, int]:
    """Oldest collection time among every priced item, and how many items
    have no known collection time. Product prices date from their
    cross-chain cache fetch; produce prices date from each row's own
    lastUpdated in the standard produce frame. Dating the basket by its
    oldest price is the honest bound: no total here is fresher than that.
    None when nothing is dated. A produce-only basket used to answer None
    here, so its total read as undated while the homepage showed a date."""
    stamps = []
    unknown = 0
    for bc in barcodes:
        try:
            fetched = D.source_fetched_at(f"xchain_{bc}.json")
        except Exception:
            fetched = None
        if fetched is None:
            unknown += 1
        else:
            stamps.append(float(fetched))
    keys = [key for key in dict.fromkeys(produce_keys) if key]
    if keys:
        rows = {}
        try:
            if produce_std is not None and not produce_std.empty:
                wanted = produce_std[produce_std["key"].isin(keys)]
                for key, group in wanted.groupby("key"):
                    rows[str(key)] = group["updated"].tolist() if "updated" in group else []
        except Exception:
            rows = {}
        for key in keys:
            dated = [s for s in (_stamp(v) for v in rows.get(str(key), [])) if s is not None]
            if dated:
                stamps.extend(dated)
            else:
                unknown += 1
    if not stamps:
        return None, unknown
    return datetime.fromtimestamp(min(stamps), UTC).isoformat(), unknown


@router.post("/basket")
def basket(req: BasketRequest) -> dict:
    key = key_for(req.model_dump())
    cached = CACHE.get(key)
    if cached is not MISS:
        return cached
    result = _price_basket(req)
    CACHE.set(key, result)
    return result


def _core(req: BasketRequest) -> dict:
    """Price the list once, place-independent. Cached by the items alone."""
    key = key_for([item.model_dump() for item in req.items])
    cached = CORE_CACHE.get(key)
    if cached is not MISS:
        return cached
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
    names = hoods.hood_names()
    produce_keys = [item.key for item in req.items if item.kind == "produce" and item.key]
    prices_as_of, undated = _prices_as_of(
        [bc for bc in barcodes if bc in prices], produce_std, produce_keys
    )
    core = {
        "res": res,
        "barcodes": barcodes,
        "priced": set(prices),
        "stores": stores,
        "ranked": ranked,
        "banners": banners,
        "pairs": pairs,
        # Every compared store with a mapped area, so the map can show each town's cheapest store.
        "areas": towns.area_summary(stores, res.n_items),
        "country_hoods": towns.hood_summary(stores, None, names, res.n_items),
        "names": names,
        "prices_as_of": prices_as_of,
        "undated_barcodes": undated,
    }
    CORE_CACHE.set(key, core)
    return core


def _price_basket(req: BasketRequest) -> dict:
    core = _core(req)
    res, stores = core["res"], core["stores"]
    picked = towns.area_stores(stores, req.area, n_items=res.n_items) if req.area else stores.iloc[0:0]
    hood_rows = (
        towns.hood_summary(stores, req.area, core["names"], res.n_items)
        if req.area
        else stores.iloc[0:0]
    )
    in_hood = (
        towns.hood_stores(stores, req.area, req.hood, n_items=res.n_items)
        if req.area and req.hood is not None
        else stores.iloc[0:0]
    )
    return {
        "items": records(res.items),
        "typical_total": round(float(res.typical_total), 2),
        "missing_barcodes": [bc for bc in core["barcodes"] if bc not in core["priced"]],
        # Honest scale and age for the headline: how many stores were actually
        # compared, and when the oldest price behind the totals was collected.
        "compared_stores": int(len(stores)),
        "eligible_stores": int(len(core["ranked"])),
        "prices_as_of": core["prices_as_of"],
        "undated_barcodes": core["undated_barcodes"],
        "stores": records(core["ranked"].head(20)),
        "banners": records(core["banners"]),
        "pairs": records(core["pairs"].head(10)),
        "areas": records(core["areas"]),
        "area": req.area,
        "area_stores": records(picked, AREA_COLUMNS),
        "hoods": records(hood_rows),
        "all_hoods": records(core["country_hoods"]),
        "hood": req.hood,
        "hood_stores": records(in_hood, AREA_COLUMNS),
    }
