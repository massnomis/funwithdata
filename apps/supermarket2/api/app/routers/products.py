"""Search and price comparison for one product."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Query

from .. import bridge
from ..bridge import data as D
from ..errors import upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["products"])
BARCODE = re.compile(r"^\d{8,14}$")


def _prices_as_of(cache_name: str) -> str | None:
    """ISO fetch time of the saved source answer, so the page can date its prices by when
    they were collected, not by when this response was assembled. None when unknown."""
    fetched_at = D.source_fetched_at(cache_name)
    if fetched_at is None:
        return None
    return datetime.fromtimestamp(fetched_at, UTC).isoformat()


def searched_as(term: str) -> str:
    """The catalogue words for a visitor's search. Chains name products in
    Hebrew only, so common English words are searched under their Hebrew
    name, as Supermarket Explorer does (config.ENGLISH_TERMS is the one
    shared list). Anything else is searched exactly as typed."""
    try:
        terms = getattr(bridge.config, "ENGLISH_TERMS", {}) or {}
    except Exception:  # a data checkout without the list: search as typed
        terms = {}
    words = " ".join(term.lower().split())
    if words in terms:
        return terms[words]
    parts = words.split()
    if len(parts) > 1 and all(part in terms for part in parts):
        return " ".join(terms[part] for part in parts)
    return term


def _barcode(raw: str) -> int:
    if not BARCODE.match(raw):
        raise HTTPException(status_code=400, detail="A barcode is 8 to 14 digits.")
    return int(raw)


@router.get("/search")
def search(
    q: str = Query(min_length=2, max_length=80),
    offset: int = Query(0, ge=0, le=100_000),
    limit: int = Query(60, ge=1, le=200),
) -> dict:
    term = q.strip()
    if BARCODE.match(term):
        raise HTTPException(status_code=400, detail="Search by name; barcodes open directly.")
    looked_up = searched_as(term)
    with upstream():
        found = D.search_products(looked_up)
    results = records(
        found.iloc[offset : offset + limit], ["barcode", "name", "manufacturer", "feeds"]
    )
    for row in results:
        row["barcode"] = str(row["barcode"])
    normalised = " ".join(looked_up.split())[:60]  # the name search_products saves under
    return {
        "query": term,
        "searched_as": looked_up,
        "count": len(found),
        "offset": offset,
        "results": results,
        "prices_as_of": _prices_as_of(D.search_cache_name(normalised)),
    }


@router.get("/products/{barcode}")
def product(barcode: str) -> dict:
    bc = _barcode(barcode)
    with upstream():
        pp = D.product_prices(bc)
    if pp.empty:
        raise HTTPException(
            status_code=404, detail="No chain has a current price for this barcode."
        )
    stores = pp.stores.sort_values("price", ignore_index=True)
    banners = D.banner_summary(stores, pp.typical)
    cheapest = stores.iloc[0]
    priciest = stores.iloc[-1]
    return {
        "barcode": str(bc),
        "prices_as_of": _prices_as_of(f"xchain_{bc}.json"),
        "name": pp.name,
        "manufacturer": pp.manufacturer,
        "stats": {
            "typical": round(float(pp.typical), 2),
            "min": round(float(cheapest["price"]), 2),
            "max": round(float(priciest["price"]), 2),
            "stores": int(len(stores)),
            "banners": int(banners["banner"].nunique()) if not banners.empty else 0,
        },
        "cheapest": {
            "banner": cheapest["banner"],
            "store": cheapest["store_name"],
            "city": cheapest.get("city_en") or cheapest.get("city_key") or "",
            "price": round(float(cheapest["price"]), 2),
        },
        "banners": records(
            banners, ["banner", "brand", "stores", "min", "median", "max", "vs_typical"]
        ),
        "stores": records(
            stores,
            [
                "store_id",
                "banner",
                "brand",
                "store_name",
                "city_en",
                "city_key",
                "price",
                "lat",
                "lon",
                "dot_lat",
                "dot_lon",
            ],
        ),
    }


@router.get("/products/{barcode}/deals")
def deals(barcode: str) -> dict:
    bc = _barcode(barcode)
    with upstream():
        pp = D.product_prices(bc)
        promos = D.product_promotions(pp)
    return {"barcode": str(bc), "deals": records(promos)}


@router.get("/stores/{store_id}/price")
def store_price(store_id: str, barcode: str) -> dict:
    bc = _barcode(barcode)
    with upstream():
        pp = D.product_prices(bc)
    if pp.empty:
        raise HTTPException(status_code=404, detail="No current price for this barcode.")
    rows = pp.stores
    here = rows[rows["store_id"] == store_id]
    if here.empty:
        return {"found": False, "barcode": str(bc)}
    price = float(here["price"].iloc[0])
    store = here.iloc[0]
    town = rows[(rows["city_key"] == store["city_key"]) & (store["city_key"] != "")]
    return {
        "found": True,
        "barcode": str(bc),
        "price": round(price, 2),
        "typical": round(float(pp.typical), 2),
        "rank": int((rows["price"] < price).sum()) + 1,
        "of": int(len(rows)),
        "town_cheapest": round(float(town["price"].min()), 2) if not town.empty else None,
        "town_cheapest_store": (
            {"banner": town.iloc[0]["banner"], "store": town.iloc[0]["store_name"]}
            if not town.empty
            else None
        ),
    }
