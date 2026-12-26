"""Meat & cheese: beef and cheese priced per kilo, banner by banner.

Products come from searching the chains' product names for beef and cheese
words. A product is kept only when its pack size is known in kilos (weighed
items, or packs given in grams or kilos), so every price is per kilo.

Banners are compared on the same products. For each product, a banner's
median per-kilo price is set against the national median for that product;
a banner's index is 100 plus its average gap across the products it sells.
So a banner that stocks only the dearest cuts can't look cheap just because
it sells fewer products.

Pure logic apart from the loaders and the background collection at the
bottom; no Streamlit here.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import data as D
import pandas as pd
from config import CACHE_DIR, TTL_PRICES, TTL_SEARCH
from data import ProductPrices
from produce import _basis, past_deadline

log = logging.getLogger(__name__)

# Search words sent to the chains, and the words a product name must contain.
# Anything matching an exclusion (flavourings, snacks) is dropped.
AISLES: dict[str, dict] = {
    "beef": {
        "label": "Beef",
        "search": ("בשר בקר", "אנטריקוט", "סטייק", "צלי בקר", "חזה בקר", "כתף בקר"),
        "match": ("בקר", "אנטריקוט", "סטייק"),
        # "דגנים" cereal bar, "יפס" steak chips, "חינקלי"/"גיוזה" dumplings, "מנה עסקית"
        # ready meals, "ביונד" plant-based strips. Ground beef for kebab is real beef, so no "קבב".
        "exclude": (
            "עוף",
            "הודו",
            "טעם",
            "פיצה",
            "דגנים",
            "יפס",
            "חינקלי",
            "גיוזה",
            "מנה עסקית",
            "ביונד",
        ),
    },
    "cheese": {
        "label": "Cheese",
        "search": (
            "גבינה צהובה",
            "גבינה לבנה",
            "גבינת שמנת",
            "קשקבל",
            "מוצרלה",
            "פרמזן",
            "בולגרית",
            "צפתית",
            "קוטג'",
            "ריקוטה",
        ),
        "match": ("גבינ", "קשקבל", "מוצרל", "פרמזן", "בולגרית", "צפתית", "קוטג", "ריקוטה"),
        "exclude": (
            "טעם",
            "פיצה",
            "במבה",
            "ביסלי",
            "חטיף",
            "פופקורן",
            "עוגי",
            "רביולי",
            "טורטליני",
            "פסטה",
            "פסטו",
        ),
    },
}

PER_TERM = 8  # most widely listed products kept per search word
MIN_PRODUCTS = 5  # a banner needs this many of the products to be ranked (3 let a 3-product banner top the headline)
MIN_STORE_PRODUCTS = 3  # a single store is coloured on the map from at least this many products
MIN_BARCODE = 10_000_000  # shorter numbers are internal codes, not products


def wanted(name: str, match: Iterable[str], exclude: Iterable[str]) -> bool:
    text = name or ""
    return any(m in text for m in match) and not any(x in text for x in exclude)


def find_products(
    search: Iterable[str],
    match: Iterable[str],
    exclude: Iterable[str],
    per_term: int = PER_TERM,
    items_for=None,
) -> dict[int, float]:
    """barcode -> kilos in one pack, for the most widely listed matching products.
    `items_for(term)` supplies a search's items; the page path reads them
    through the cache, the collection job passes what it just collected."""
    kilos: dict[int, float] = {}
    for term in search:
        feeds: dict[int, int] = {}
        pack: dict[int, float] = {}
        for item in (items_for or D.raw_search_items)(term):
            barcode = int(item.get("productBarcode") or 0)
            if barcode < MIN_BARCODE or not wanted(item.get("productName", ""), match, exclude):
                continue
            feeds[barcode] = feeds.get(barcode, 0) + 1
            basis = _basis(item)
            if basis and basis[0] == "kg" and barcode not in pack:
                pack[barcode] = basis[1]
        ranked = sorted(pack, key=lambda bc: feeds[bc], reverse=True)[:per_term]
        for bc in ranked:
            kilos.setdefault(bc, pack[bc])
    return kilos


ROW_COLS = ["barcode", "product", "store_id", "banner", "brand", "store_name", "city", "per_kg"]


def per_kilo_rows(pp: ProductPrices, kilos: float) -> pd.DataFrame:
    """One row per store: the product's shelf price per kilo there."""
    cols = ROW_COLS
    s = pp.stores
    if s.empty or kilos <= 0:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(
        {
            "barcode": pp.barcode,
            "product": pp.name,
            "store_id": s["store_id"].values,
            "banner": s["banner"].values,
            "brand": s["brand"].values,
            "store_name": s["store_name"].values,
            "city": s["city"].values,
            "per_kg": (s["price"] / kilos).values,
        }
    )
    return out[cols]


def banner_index(rows: pd.DataFrame, min_products: int = MIN_PRODUCTS) -> pd.DataFrame:
    """Banners ranked cheapest first. `index` is 100 at the national median."""
    cols = ["banner", "brand", "index", "vs_typical", "products", "stores"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    typical = rows.groupby("barcode")["per_kg"].median().rename("typical")
    per_banner = (
        rows.groupby(["banner", "barcode"])
        .agg(
            brand=("brand", "first"),
            per_kg=("per_kg", "median"),
        )
        .reset_index()
        .join(typical, on="barcode")
    )
    per_banner["gap"] = (per_banner["per_kg"] / per_banner["typical"] - 1) * 100
    out = (
        per_banner.groupby("banner")
        .agg(
            brand=("brand", "first"),
            vs_typical=("gap", "mean"),
            products=("barcode", "nunique"),
        )
        .reset_index()
    )
    stores = rows.groupby("banner")["store_id"].nunique().rename("stores")
    out = out.join(stores, on="banner")
    out = out[out["products"] >= min_products].copy()
    out["index"] = 100 + out["vs_typical"]
    return out[cols].sort_values("index", ignore_index=True)


def store_index(rows: pd.DataFrame, min_products: int = MIN_STORE_PRODUCTS) -> pd.DataFrame:
    """One row per store: `vs_typical`, its average percent gap to each product's national
    typical price per kilo, over the products it lists. Stores listing fewer than
    `min_products` are left out, so one odd cut can't colour a store."""
    cols = ["store_id", "vs_typical", "products"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    typical = rows.groupby("barcode")["per_kg"].median().rename("typical")
    df = rows.join(typical, on="barcode")
    df["gap"] = (df["per_kg"] / df["typical"] - 1) * 100
    out = (
        df.groupby("store_id")
        .agg(vs_typical=("gap", "mean"), products=("barcode", "nunique"))
        .reset_index()
    )
    return out[out["products"] >= min_products][cols].reset_index(drop=True)


def product_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per product: its national typical price per kilo and the cheapest store."""
    cols = ["product", "typical_kg", "cheapest_kg", "cheapest_banner", "cheapest_store", "stores"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    grouped = rows.groupby("barcode")
    cheapest = rows.loc[grouped["per_kg"].idxmin()].set_index("barcode")
    out = pd.DataFrame(
        {
            "product": grouped["product"].first(),
            "typical_kg": grouped["per_kg"].median(),
            "cheapest_kg": cheapest["per_kg"],
            "cheapest_banner": cheapest["banner"],
            "cheapest_store": cheapest["store_name"],
            "stores": grouped["store_id"].nunique(),
        }
    )
    return out.sort_values("typical_kg", ignore_index=True)


def load(aisle: str, search: Iterable[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-store rows, product summary) for one aisle. Slow the first time:
    it fetches every product's prices from the API (cached afterwards).

    `search` limits the aisle to those search words, so a caller serving from a
    cache can show the cuts already collected instead of failing on a word
    nobody has collected yet."""
    spec = AISLES[aisle]
    kilos = find_products(
        spec["search"] if search is None else search, spec["match"], spec["exclude"]
    )
    prices = D.many_product_prices(list(kilos)) if kilos else {}
    # The search listing and the price record can carry different names, so the
    # exclusions are checked again on the name the table shows.
    prices = {
        bc: pp
        for bc, pp in prices.items()
        if not any(x in (pp.name or "") for x in spec["exclude"])
    }
    frames = [per_kilo_rows(pp, kilos[bc]) for bc, pp in prices.items()]
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ROW_COLS)
    return rows, product_summary(rows)


# ===========================================================================
#  Background collection (jobs.py, about every 6 hours)
#
#  Basket Map serves this app's saved searches and prices read-only and
#  refuses them once they are over three days old, so somebody has to keep
#  collecting them even when no visitor opens the meat page here. That is
#  this job: every aisle's search words, then the cross-chain prices of the
#  products they find. Collection waits for the upstream (data.refresh_*):
#  the page calls are stale-while-revalidate, so a job using them would
#  record success while a background thread 504'd unseen. A saved copy
#  still inside its TTL (search 6 h, prices 4 h) costs no upstream call.
#  The pass runs about every 6 h, so prices can sit a few hours past their
#  TTL between passes; the point is they never approach the 72 h refusal.
# ===========================================================================

COLLECT_EVERY_SEC = 6 * 3600
PARTIAL_RETRY_SEC = 3600  # a pass with failures retries sooner; successes are TTL hits
RECORD_FILE = os.path.join(CACHE_DIR, "meat_collection.json")
PRICE_WORKERS = 3  # half the page's fan-out; the upstream gate caps the rest


@dataclass
class Status:
    state: str = "idle"  # idle | collecting | error
    step: str = ""
    done: int = 0
    total: int = 0
    error: str = ""
    last_run: dict = field(default_factory=dict)


STATUS = Status()
_LOCK = threading.Lock()


def _search_term(term: str) -> list[dict] | None:
    """Collect one search word into the saved cache, waiting for the answer.
    None when the upstream would not answer it (it can 504 on the big
    searches for hours); the client already retries, so one call here is a
    bounded try."""
    try:
        return D.refresh_search(term)
    except Exception as err:  # one cut must not block the others
        log.warning("meat collection: search %r failed (%s: %s)", term, type(err).__name__, err)
        return None


def _fresh_enough(name: str, ttl: float, now: float) -> bool:
    fetched = D.disk_fetched_at(name)
    return fetched is not None and 0 <= now - fetched <= ttl


def collect(deadline: float | None = None) -> dict:
    """One collection pass over every aisle. Returns the run record.

    Per-term tolerant, like Basket Map's partial build: a search word the
    upstream refuses is retried once after the aisle's other words, then
    left for the next pass, while the words that answered still get their
    products priced. One aisle failing outright does not block the other.
    When the deadline (jobs.py's budget) is used up, no new search or price
    lookup is started; what was collected is still recorded, incomplete.
    """
    from concurrent.futures import ThreadPoolExecutor

    started = time.time()
    record: dict = {"started_at": started, "aisles": {}, "failed_terms": []}
    for aisle, spec in AISLES.items():
        STATUS.step = aisle
        try:
            items: dict[str, list[dict]] = {}
            for term in spec["search"]:
                if past_deadline(deadline):
                    break
                got = _search_term(term)
                if got is not None:
                    items[term] = got
            failed = [term for term in spec["search"] if term not in items]
            # One spaced retry, but only when something in the aisle answered:
            # if every word was refused the upstream is down, and retrying
            # them all at once just doubles the grind. The next pass tries again.
            if items:
                for term in failed:
                    if past_deadline(deadline):
                        break
                    got = _search_term(term)
                    if got is not None:
                        items[term] = got
            failed = [term for term in spec["search"] if term not in items]
            record["failed_terms"] += failed
            wanted = (
                list(
                    find_products(
                        list(items), spec["match"], spec["exclude"], items_for=items.__getitem__
                    )
                )
                if items
                else []
            )

            def price_one(barcode: int) -> bool:
                return not past_deadline(deadline) and D.refresh_prices(barcode)

            with ThreadPoolExecutor(PRICE_WORKERS) as pool:
                priced = sum(pool.map(price_one, wanted)) if wanted else 0
            now = time.time()
            record["aisles"][aisle] = {
                "terms": len(items),
                "terms_total": len(spec["search"]),
                "terms_fresh": sum(
                    _fresh_enough(D.search_cache_name(t), TTL_SEARCH, now) for t in items
                ),
                "products": len(wanted),
                "priced": priced,
                "prices_fresh": priced,
            }
        except Exception:
            log.exception("meat collection: %s aisle failed", aisle)
            record["aisles"][aisle] = {
                "terms": 0,
                "terms_total": len(spec["search"]),
                "terms_fresh": 0,
                "products": 0,
                "priced": 0,
                "prices_fresh": 0,
            }
            record["failed_terms"] += [
                t for t in spec["search"] if t not in record["failed_terms"]
            ]
        STATUS.done += 1
    record["finished_at"] = time.time()
    record["seconds"] = round(record["finished_at"] - started, 1)
    # terms_fresh too: a search whose save failed returns items it never
    # persisted, and must not count as a complete pass.
    record["complete"] = not record["failed_terms"] and all(
        a["priced"] == a["products"] and a["terms_fresh"] == a["terms"]
        for a in record["aisles"].values()
    )
    return record


def _record_age() -> tuple[float, bool] | None:
    """(seconds since the last recorded pass, whether it was complete)."""
    try:
        with open(RECORD_FILE, encoding="utf-8") as f:
            record = json.load(f)
        age = time.time() - float(record["finished_at"])
        if age < 0:  # clock skew: do not let a future stamp stall collection
            return None
        return age, bool(record.get("complete", True))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_record(record: dict) -> bool:
    tmp = f"{RECORD_FILE}.{os.getpid()}.tmp"
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, RECORD_FILE)
        return True
    except OSError as err:
        log.warning("meat collection: could not save the run record: %s", err)
        return False


def refresh(force: bool = False, deadline: float | None = None) -> None:
    """Collect meat & cheese about every 6 hours. Safe to call often: the
    run record (not process memory, so restarts do not re-collect) is the
    schedule, and jobs.py's file lock plus this lock keep passes apart."""
    if not _LOCK.acquire(blocking=False):
        return
    try:
        last = _record_age()
        if not force and last is not None:
            age, complete = last
            if age < (COLLECT_EVERY_SEC if complete else PARTIAL_RETRY_SEC):
                return
        STATUS.state, STATUS.done, STATUS.total = "collecting", 0, len(AISLES)
        record = collect(deadline)
        STATUS.last_run = record
        collected = sum(a["terms"] for a in record["aisles"].values())
        if not collected:
            # Nothing answered: no run record, so the jobs loop's backoff
            # (15 min doubling to 6 h) paces the next try instead.
            STATUS.state = "error"
            STATUS.error = "no meat or cheese search answered"
            log.warning("meat collection: %s", STATUS.error)
            return
        if not _save_record(record):
            # Without the record the next loop would recollect; error state
            # engages the jobs loop's backoff instead.
            STATUS.state, STATUS.error = "error", "could not save the run record"
            return
        STATUS.state, STATUS.error, STATUS.step = "idle", "", ""
        log.info(
            "meat collection: %s; failed terms: %s; %.0fs",
            "; ".join(
                f"{aisle} {a['terms']}/{a['terms_total']} terms "
                f"({a['terms_fresh']} fresh), {a['priced']}/{a['products']} priced "
                f"({a['prices_fresh']} fresh)"
                for aisle, a in record["aisles"].items()
            ),
            ", ".join(record["failed_terms"]) or "none",
            record["seconds"],
        )
    except Exception as exc:  # keep the jobs loop alive; show the error
        log.exception("meat collection failed")
        STATUS.state, STATUS.error = "error", str(exc)
    finally:
        _LOCK.release()
