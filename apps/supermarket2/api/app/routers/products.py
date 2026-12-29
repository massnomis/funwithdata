"""Search and price comparison for one product."""

from __future__ import annotations

import re
import time
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from .. import bridge
from ..bridge import data as D
from ..errors import upstream
from ..frames import records
from ..logic.popular import rank_search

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


# ---------------------------------------------------------------------------
# Catalogue fallback.
#
# This API is read-only: a name search only answers when the Streamlit app
# has already collected that exact word into the shared cache. Nobody had
# collected חלב / במבה / לחם, so "milk" 404'd even though the catalogue job
# searches those very words every 12 h for the deals scan and prices the
# most-sold products it finds. Until a word's full search is collected
# (catalog.py now saves the searches it runs), answer from that catalogue:
# real collected products with real typical prices, labelled as the
# most-sold subset they are — never dressed up as a full search.
# ---------------------------------------------------------------------------

CATALOGUE_NOTE = (
    "Showing the most-sold products already collected for this word. "
    "A full search for it is being collected now."
)


def _collecting(kind: str, value: str, extra: dict) -> JSONResponse:
    """Enqueue on-demand collection and answer 202 collecting, so clients
    poll this same endpoint until prices land. A proven not-found (the
    upstream was actually asked) is the only 404; a full queue is 503."""
    queued = bridge.enqueue_collection(kind, value)
    state = queued.get("state")
    if state == "not_found":
        raise HTTPException(
            status_code=404,
            detail="Collected and checked: no chain has a current price for this "
            + ("barcode." if kind == "barcode" else "search."),
        )
    if state == "busy":
        raise HTTPException(
            status_code=503,
            detail="The collection queue is full right now. Try again in a minute.",
        )
    body = {
        "state": "collecting",
        "retry_after": queued.get("retry_after") or 5,
        "detail": "Collecting prices now — this page will update itself.",
        **extra,
    }
    return JSONResponse(body, status_code=202)


def _norm(text: object) -> str:
    """Search words with geresh and quote marks dropped, so a visitor who
    types קוטג or ציפס still matches קוטג' / צ'יפס as the feeds spell them
    (and the other way round)."""
    stripped = re.sub(r"['\"׳״`]", "", str(text or ""))
    return " ".join(stripped.lower().split())


# ---------------------------------------------------------------------------
# Visitor labels for the cheapest store.
#
# The data layer marks a chain's second price list "(feed 2)" so its rows
# never merge with the first list's, names a store the feed left unnamed
# "Store 40", and leaves the town blank when the feed publishes none.
# Those are internal spellings, not things a visitor can act on. Say what
# is known and label the rest unknown; never invent a name or a town.
# ---------------------------------------------------------------------------

_FEED_SUFFIX = re.compile(r"\s*\((?:feed (\d+)|other feed)\)$", re.IGNORECASE)
_UNNAMED_STORE = re.compile(r"^Store (\d+)$")


def banner_label(name: object) -> str:
    """A banner as a visitor should read it: a second price list from the
    same chain stays a separate row, said in plain words."""
    text = str(name or "").strip()
    if not text:
        return "Chain name not published"
    return _FEED_SUFFIX.sub(
        lambda m: f" (price list {m.group(1)})" if m.group(1) else " (another price list)",
        text,
    )


def store_label(name: object) -> str:
    """A store name, or an honest unknown keeping the feed's store number."""
    text = str(name or "").strip()
    if not text:
        return "Store name not published"
    unnamed = _UNNAMED_STORE.match(text)
    if unnamed:
        return f"Unnamed store (no. {unnamed.group(1)})"
    return text


def city_label(name: object) -> str:
    """A town, or an honest unknown when the feed publishes none."""
    return str(name or "").strip() or "town not published"


def catalogue_results(rows: list[dict], term: str) -> list[dict]:
    """Catalogue products matching a search word, most widely sold first.

    A row matches when it was collected under exactly this word (the
    catalogue job's own search term) or when every word of the search
    appears in the product name. Pure, so the ranking is unit-testable
    without a catalogue file."""
    wanted = _norm(term)
    words = wanted.split()
    if not words:
        return []
    matched = []
    for row in rows:
        name = _norm(row.get("name"))
        collected_under = _norm(row.get("term"))
        exact_term = collected_under == wanted
        if not exact_term and not all(word in name for word in words):
            continue
        matched.append(
            (
                exact_term,
                name.startswith(wanted),
                row.get("stores") or 0,
                {
                    "barcode": str(row.get("barcode")),
                    "name": row.get("name") or "",
                    "manufacturer": None,
                    "feeds": None,
                    "stores": row.get("stores"),
                    "typical": row.get("typical"),
                    "min": row.get("min"),
                    "term": row.get("term"),
                },
            )
        )
    matched.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in matched]


def _catalogue_rows() -> list[dict]:
    """The collected catalogue as plain rows; [] when it is not built yet."""
    try:
        products = bridge.catalog.products()
    except Exception:  # no catalogue file / older data checkout
        return []
    if products is None or getattr(products, "empty", True):
        return []
    return records(
        products,
        [
            "barcode",
            "name",
            "term",
            "category",
            "stores",
            "banners",
            "typical",
            "min",
            "max",
            "cheapest_banner",
            "cheapest_store",
            "cheapest_city",
        ],
    )


def _catalogue_as_of() -> str | None:
    """When the catalogue was built, so its prices carry their real age."""
    try:
        age_h = bridge.catalog.built_age()
    except Exception:
        return None
    if age_h is None:
        return None
    return datetime.fromtimestamp(time.time() - age_h * 3600, UTC).isoformat()


def _catalogue_product(bc: int) -> dict | None:
    for row in _catalogue_rows():
        if str(row.get("barcode")) == str(bc):
            return row
    return None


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
    not_collected: HTTPException | None = None
    try:
        with upstream():
            found = D.search_products(looked_up)
    except HTTPException as err:
        if err.status_code != 404:
            raise
        found, not_collected = None, err
    if found is None or found.empty:
        fallback = catalogue_results(_catalogue_rows(), looked_up)
        if fallback:
            bridge.enqueue_collection("term", looked_up)
            catalogue_as_of = _catalogue_as_of()
            return {
                "state": "collecting",
                "query": term,
                "searched_as": looked_up,
                "count": len(fallback),
                "offset": offset,
                "results": fallback[offset : offset + limit],
                # List and its typical prices both come from the catalogue
                # build, so one time honestly dates both.
                "results_as_of": catalogue_as_of,
                "prices_as_of": catalogue_as_of,
                "source": "catalogue",
                "note": CATALOGUE_NOTE,
            }
        if not_collected is not None:
            return _collecting(
                "term", looked_up, {"query": term, "searched_as": looked_up, "count": 0, "results": []}
            )
    results = records(found, ["barcode", "name", "manufacturer", "feeds"])
    for row in results:
        row["barcode"] = str(row["barcode"])
    # Most-stores first within relevance: catalogue rows carry the real
    # store count; the raw search only counts chain feeds in a capped slice.
    ranked = rank_search(results, _catalogue_rows(), looked_up)
    normalised = " ".join(looked_up.split())[:60]  # the name search_products saves under
    return {
        "query": term,
        "searched_as": looked_up,
        "count": len(found),
        "offset": offset,
        "results": ranked[offset : offset + limit],
        # Two different clocks, named for what each one dates. The search
        # answer is a product list (barcode/name/feeds); when it was
        # collected is results_as_of, not a price time. The only prices in
        # this payload are the typical/min rank_search copied from the
        # catalogue, so prices_as_of is the catalogue build time when any
        # row carries one, and None when no price is shown at all. A
        # product's own prices are dated on its product page.
        "results_as_of": _prices_as_of(D.search_cache_name(normalised)),
        "prices_as_of": (
            _catalogue_as_of()
            if any(row.get("typical") is not None or row.get("min") is not None for row in ranked)
            else None
        ),
        "source": "search",
    }


def _catalogue_product_answer(bc: int) -> dict | None:
    """A product page from the catalogue alone, when its full cross-chain
    prices have not been collected yet. Summary numbers only: no store
    list is invented, and the note says what this is."""
    row = _catalogue_product(bc)
    if row is None or row.get("typical") is None:
        return None
    return {
        "barcode": str(bc),
        "prices_as_of": _catalogue_as_of(),
        "name": row.get("name") or "",
        "manufacturer": None,
        "stats": {
            "typical": round(float(row["typical"]), 2),
            "min": round(float(row["min"]), 2) if row.get("min") is not None else None,
            "max": round(float(row["max"]), 2) if row.get("max") is not None else None,
            "stores": int(row.get("stores") or 0),
            "banners": int(row.get("banners") or 0),
        },
        "cheapest": {
            "banner": banner_label(row.get("cheapest_banner")),
            "store": store_label(row.get("cheapest_store")),
            "city": city_label(row.get("cheapest_city")),
            "price": round(float(row["min"]), 2) if row.get("min") is not None else None,
        },
        "banners": [],
        "stores": [],
        "source": "catalogue",
        "note": CATALOGUE_NOTE,
        "prices_as_of": _catalogue_as_of(),
    }


def _address_by_store() -> dict[str, str]:
    """Street address per store from the store directory, where the chain
    published one. Existing data only; a missing address stays blank."""
    try:
        directory = D.stores_df()
    except Exception:  # no directory in this data checkout
        return {}
    if directory is None or getattr(directory, "empty", True):
        return {}
    if "address" not in directory or "store_id" not in directory:
        return {}
    out: dict[str, str] = {}
    for sid, addr in zip(directory["store_id"], directory["address"].fillna("")):
        text = str(addr).strip()
        if text:
            out[str(sid)] = text
    return out


@router.get("/products/{barcode}")
def product(barcode: str) -> dict:
    bc = _barcode(barcode)
    try:
        with upstream():
            pp = D.product_prices(bc)
    except HTTPException as err:
        if err.status_code != 404:
            raise
        fallback = _catalogue_product_answer(bc)
        if fallback is not None:
            bridge.enqueue_collection("barcode", str(bc))
            fallback["state"] = "collecting"
            return fallback
        return _collecting("barcode", str(bc), {"barcode": str(bc)})
    if pp.empty:
        fallback = _catalogue_product_answer(bc)
        if fallback is not None:
            bridge.enqueue_collection("barcode", str(bc))
            fallback["state"] = "collecting"
            return fallback
        return _collecting("barcode", str(bc), {"barcode": str(bc)})
    stores = pp.stores.sort_values("price", ignore_index=True)
    banners = D.banner_summary(stores, pp.typical)
    banner_rows = records(
        banners, ["banner", "brand", "stores", "min", "median", "max", "vs_typical"]
    )
    for row in banner_rows:
        row["banner"] = banner_label(row.get("banner"))
    store_rows = records(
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
    )
    addresses = _address_by_store()
    for row in store_rows:
        row["banner"] = banner_label(row.get("banner"))
        row["store_name"] = store_label(row.get("store_name"))
        row["address"] = addresses.get(str(row.get("store_id")), "")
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
            "banner": banner_label(cheapest["banner"]),
            "store": store_label(cheapest["store_name"]),
            "city": city_label(cheapest.get("city_en") or cheapest.get("city_key")),
            "price": round(float(cheapest["price"]), 2),
        },
        "banners": banner_rows,
        "stores": store_rows,
        "source": "search",
    }


@router.get("/products/{barcode}/deals")
def deals(barcode: str) -> dict:
    bc = _barcode(barcode)
    with upstream():
        pp = D.product_prices(bc)
        promos = D.product_promotions(pp)
    return {"barcode": str(bc), "deals": records(promos)}


def _catalogue_store_price(store_id: str, bc: int) -> dict | None:
    """One store's price from the catalogue's store-price matrix, when the
    product's full cross-chain answer has not been collected yet."""
    try:
        rows = bridge.catalog.store_price_rows(bc)
    except Exception:  # older data checkout without the reader
        return None
    if rows is None or getattr(rows, "empty", True):
        return None
    here = rows[rows["store_id"].astype(str) == str(store_id)]
    if here.empty:
        return {"found": False, "barcode": str(bc), "source": "catalogue"}
    price = float(here["price"].iloc[0])
    product_row = _catalogue_product(bc) or {}
    return {
        "found": True,
        "barcode": str(bc),
        "price": round(price, 2),
        "typical": round(float(product_row["typical"]), 2)
        if product_row.get("typical") is not None
        else None,
        "rank": int((rows["price"] < price).sum()) + 1,
        "of": int(len(rows)),
        "town_cheapest": None,
        "town_cheapest_store": None,
        # These prices rest on the collected catalogue, so they carry
        # its build time; null when unknown, never a guessed date.
        "prices_as_of": _catalogue_as_of(),
        "source": "catalogue",
        "note": CATALOGUE_NOTE,
    }


@router.get("/stores/{store_id}/price")
def store_price(store_id: str, barcode: str) -> dict:
    bc = _barcode(barcode)
    try:
        with upstream():
            pp = D.product_prices(bc)
    except HTTPException as err:
        if err.status_code != 404:
            raise
        fallback = _catalogue_store_price(store_id, bc)
        if fallback is not None:
            return fallback
        raise
    if pp.empty:
        fallback = _catalogue_store_price(store_id, bc)
        if fallback is not None:
            return fallback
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
            {
                "banner": banner_label(town.iloc[0]["banner"]),
                "store": store_label(town.iloc[0]["store_name"]),
            }
            if not town.empty
            else None
        ),
        "prices_as_of": _prices_as_of(f"xchain_{bc}.json"),
    }
