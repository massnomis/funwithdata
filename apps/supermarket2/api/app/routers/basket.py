"""Basket builder: price a shopping list at every store, and the best two-store split."""

from __future__ import annotations

import threading
from contextlib import contextmanager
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
DIRECTORY_COLUMNS = ["store_id", "lat", "lon", "dot_lat", "dot_lon", "area_id", "city_en", "address", "city", "feed_at"]
# Samuel 2026-12-31: a price file older than a week is stale — warned, kept
# listed, but never allowed to silently win cheapest.
STALE_DAYS = 7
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
    "prices_as_of",
    "stale",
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


def _finite(value) -> float | None:
    try:
        number = float(value)
    except Exception:
        return None
    return number if number == number and abs(number) != float("inf") else None


def _records(frame) -> list[dict]:
    try:
        if frame is None or frame.empty:
            return []
        return frame.to_dict("records")
    except Exception:
        return []


def _fetched(barcode) -> float | None:
    try:
        return _finite(D.source_fetched_at(f"xchain_{barcode}.json"))
    except Exception:
        return None


def _produce_rows(produce_std, key) -> list[dict]:
    return [
        row
        for row in _records(produce_std)
        if str(row.get("key")) == str(key) and _finite(row.get("price")) is not None
    ]


def _oldest_stamp(rows) -> float | None:
    stamps = [s for s in (_stamp(row.get("updated")) for row in rows) if s is not None]
    return min(stamps) if stamps else None


def _produce_stamp_at_store(produce_std, key, store_id) -> float | None:
    """Collection time of the produce row the cheapest store is charged for:
    its cheapest variety of the item, as the basket engine picks it."""
    rows = [r for r in _produce_rows(produce_std, key) if str(r.get("store_id")) == str(store_id)]
    if not rows:
        return None
    cheapest = min(_finite(r["price"]) for r in rows)
    return _oldest_stamp([r for r in rows if _finite(r["price"]) == cheapest])


def _produce_typical_stamp(produce_std, key) -> float | None:
    """Collection time behind the typical produce price: the middle row(s)
    of the per-store cheapest rows whose median is the typical price."""
    per_store: dict[str, dict] = {}
    for row in _produce_rows(produce_std, key):
        sid = str(row.get("store_id"))
        held = per_store.get(sid)
        if held is None or _finite(row["price"]) < _finite(held["price"]):
            per_store[sid] = row
    rows = sorted(per_store.values(), key=lambda r: _finite(r["price"]))
    if not rows:
        return None
    middle = rows[(len(rows) - 1) // 2 : len(rows) // 2 + 1]
    return _oldest_stamp(middle)


def _product_rows_at_store(prices, barcodes, store_id) -> list[tuple[float, int]]:
    found = []
    for bc in barcodes:
        for row in _records(getattr(prices.get(int(bc)), "stores", None)):
            price = _finite(row.get("price"))
            if price is not None and str(row.get("store_id")) == str(store_id):
                found.append((price, int(bc)))
    return found


def _product_stamp_at_store(prices, barcodes, store_id) -> float | None:
    """Fetch time of the barcode the cheapest store is charged for: the
    cheapest of the item's interchangeable barcodes at that store."""
    found = _product_rows_at_store(prices, barcodes, store_id)
    if not found:
        return None
    cheapest = min(price for price, _ in found)
    stamps = [s for s in (_fetched(bc) for price, bc in found if price == cheapest) if s]
    return min(stamps) if stamps else None


def _product_typical_stamp(prices, barcodes) -> float | None:
    """Fetch time behind the typical product price: the barcode whose
    typical price the basket engine uses for the estimate."""
    typicals = []
    for bc in barcodes:
        typical = _finite(getattr(prices.get(int(bc)), "typical", None))
        if typical is not None:
            typicals.append((typical, int(bc)))
    if not typicals:
        # No typical recorded, but a fetched price list is still a dated
        # source: every row in it shares the fetch time.
        stamps = [s for s in (_fetched(bc) for bc in barcodes if int(bc) in prices) if s]
        return min(stamps) if stamps else None
    chosen = min(typicals)[1] if len(typicals) > 1 else typicals[0][1]
    return _fetched(chosen)


def _cheapest_store_id(ranked, n_items: int):
    """The store whose total headlines the answer, mirroring the web page:
    among the ranked stores shown, complete lists first, then cheapest
    estimated total, then the one listing more items."""
    shown = []
    for order, row in enumerate(_records(ranked)[:20]):
        total = _finite(row.get("est_total"))
        carried = _finite(row.get("carried")) or 0
        if total is not None:
            # Ranked order breaks ties, as the page's stable sort does.
            # Stale stores rank below fresh ones at the same completeness.
            stale_tier = 1 if row.get("stale") else 0
            shown.append(
                (max(0, n_items - carried), stale_tier, total, -carried, order, row.get("store_id"))
            )
    return min(shown)[5] if shown else None


def _store_stamp(item, prices, produce_std, store_id) -> float | None:
    """Price-file time behind one item at one store: the chain feed time for
    products, the row's own lastUpdated for produce."""
    if item["kind"] == "produce":
        return _produce_stamp_at_store(produce_std, item.get("key"), store_id)
    stamps = []
    for bc in item.get("barcodes") or []:
        for row in _records(getattr(prices.get(int(bc)), "stores", None)):
            if str(row.get("store_id")) == str(store_id) and _finite(row.get("price")) is not None:
                stamp = _stamp(row.get("feed_at"))
                if stamp is not None:
                    stamps.append(stamp)
    return min(stamps) if stamps else None


def _annotate_staleness(stores, items, res, prices, produce_std, now=None):
    """Add per-store prices_as_of / price_age_days / stale columns.

    A store's date is the oldest price-file time behind the items it lists
    (falling back to its directory feed time). Older than STALE_DAYS, or
    undated, is stale: kept listed and flagged, demoted in ranking."""
    if stores is None or stores.empty:
        return stores
    now = now if now is not None else datetime.now(UTC).timestamp()
    carried_by_store = {}
    try:
        lines = res.lines
        if lines is not None and not lines.empty:
            for sid, row in lines.iterrows():
                carried_by_store[str(sid)] = row.to_dict()
    except Exception:
        carried_by_store = {}
    dates, ages, stale_flags = [], [], []
    for row in _records(stores):
        sid = row.get("store_id")
        carried = carried_by_store.get(str(sid), {})
        stamps = []
        for item in items:
            if _finite(carried.get(item["id"])) is not None:
                stamp = _store_stamp(item, prices, produce_std, sid)
                if stamp is not None:
                    stamps.append(stamp)
        if not stamps:
            feed = _stamp(row.get("feed_at"))
            if feed is not None:
                stamps.append(feed)
        if stamps:
            oldest = min(stamps)
            age_days = max(0.0, (now - oldest) / 86400)
            dates.append(datetime.fromtimestamp(oldest, UTC).isoformat())
            ages.append(round(age_days, 1))
            stale_flags.append(age_days > STALE_DAYS)
        else:
            dates.append(None)
            ages.append(None)
            stale_flags.append(True)
    stores = stores.copy()
    stores["prices_as_of"] = dates
    stores["price_age_days"] = ages
    stores["stale"] = stale_flags
    return stores


def _prices_as_of(items, res, ranked, prices, produce_std=None) -> tuple[str | None, str | None, int]:
    """Oldest and newest collection time among the price rows behind the
    cheapest basket total shown, and how many items have no known collection
    time. The oldest is the headline date; the newest of the same stamps only
    closes the range.

    The date describes the total the visitor is reading: that store's own
    row for each item it lists (produce rows carry their own lastUpdated;
    product rows date from their cross-chain cache fetch), and the
    typical-price source for each item it does not list and the total
    estimates. An item priced nowhere is left out of the total and counted
    undated. Dating by the oldest row anywhere for each item made a
    produce basket read years old because some other store's row was,
    while every price in the total was collected this week; rows at the
    cheapest store that are genuinely old still date the total old.
    Unknown stays unknown, never now. None when nothing is dated."""
    store_id = _cheapest_store_id(ranked, len(items))
    if store_id is None:
        return None, None, len(items)
    carried = {}
    try:
        lines = res.lines
        if lines is not None and not lines.empty and store_id in lines.index:
            carried = lines.loc[store_id].to_dict()
    except Exception:
        carried = {}
    priced = {
        row.get("id")
        for row in _records(res.items)
        if (_finite(row.get("stores")) or 0) > 0
    }
    stamps = []
    unknown = 0
    for item in items:
        stamp = None
        if _finite(carried.get(item["id"])) is not None:
            if item["kind"] == "produce":
                stamp = _produce_stamp_at_store(produce_std, item.get("key"), store_id)
            else:
                stamp = _product_stamp_at_store(prices, item.get("barcodes") or [], store_id)
        elif item["id"] in priced:
            if item["kind"] == "produce":
                stamp = _produce_typical_stamp(produce_std, item.get("key"))
            else:
                stamp = _product_typical_stamp(prices, item.get("barcodes") or [])
        if stamp is None:
            unknown += 1
        else:
            stamps.append(stamp)
    if not stamps:
        return None, None, unknown
    oldest, newest = (datetime.fromtimestamp(s, UTC).isoformat() for s in (min(stamps), max(stamps)))
    return oldest, newest, unknown


@router.post("/basket")
def basket(req: BasketRequest) -> dict:
    key = key_for(req.model_dump())
    cached = CACHE.get(key)
    if cached is not MISS:
        return cached
    result = _price_basket(req)
    CACHE.set(key, result)
    return result


_FLIGHT_GUARD = threading.Lock()
_FLIGHTS: dict[str, list] = {}


@contextmanager
def _single_flight(key: str):
    """One pricing run per list at a time. A repeat of a list still being priced
    (a retry after the browser gave up, or a second tap) waits for that run and
    reads its cached answer, instead of repricing every store again."""
    with _FLIGHT_GUARD:
        flight = _FLIGHTS.get(key)
        if flight is None:
            flight = _FLIGHTS[key] = [threading.Lock(), 0]
        flight[1] += 1
    try:
        with flight[0]:
            yield
    finally:
        with _FLIGHT_GUARD:
            flight[1] -= 1
            if flight[1] == 0:
                del _FLIGHTS[key]


def _core(req: BasketRequest) -> dict:
    """Price the list once, place-independent. Cached by the items alone."""
    key = key_for([item.model_dump() for item in req.items])
    cached = CORE_CACHE.get(key)
    if cached is not MISS:
        return cached
    with _single_flight(key):
        cached = CORE_CACHE.get(key)
        if cached is not MISS:
            return cached
        core = _price_core(req)
        CORE_CACHE.set(key, core)
        return core


def _price_core(req: BasketRequest) -> dict:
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
    stores = _annotate_staleness(stores, payload, res, prices, produce_std)
    ranked = towns.ranked_stores(stores, res.n_items) if not stores.empty else stores
    names = hoods.hood_names()
    prices_as_of, prices_newest, undated = _prices_as_of(payload, res, ranked, prices, produce_std)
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
        "prices_newest": prices_newest,
        "undated_barcodes": undated,
        "prices_stale": bool(
            prices_as_of
            and (datetime.now(UTC) - datetime.fromisoformat(prices_as_of)).days > STALE_DAYS
        ),
        "stale_stores": int(stores["stale"].sum()) if "stale" in stores else 0,
        "stale_days": STALE_DAYS,
    }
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
        # compared, and when the oldest price behind the cheapest total was collected.
        "compared_stores": int(len(stores)),
        "eligible_stores": int(len(core["ranked"])),
        "prices_as_of": core["prices_as_of"],
        "prices_newest": core["prices_newest"],
        "undated_barcodes": core["undated_barcodes"],
        "prices_stale": core["prices_stale"],
        "stale_stores": core["stale_stores"],
        "stale_days": core["stale_days"],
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
