"""
The aisle catalogue and the deals scan.

A background job searches a list of everyday words per aisle ("חלב",
"שוקולד", "אבקת כביסה", ...), keeps the most widely sold products for each,
prices every one at every store, and checks the big chains' promotions on the
most popular. From that it finds:

* store prices far below the product's national typical price,
* banners whose usual price is well under everyone else's,
* promotions whose per-item price beats the shelf price by a lot.

It also gives the basket page a browsable list of products per aisle.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import data as D
import produce
import numpy as np
import pandas as pd
from categories import CATEGORY_ORDER, categorize
from config import CACHE_DIR
from osm_client import OSMClient, OSMError, OSMNotFound

log = logging.getLogger(__name__)

PRODUCTS_FILE = os.path.join(CACHE_DIR, "catalog_products.parquet")
STORE_DEALS_FILE = os.path.join(CACHE_DIR, "catalog_store_deals.parquet")
BANNERS_FILE = os.path.join(CACHE_DIR, "catalog_banners.parquet")
PROMOS_FILE = os.path.join(CACHE_DIR, "catalog_promos.parquet")
# Every store's price for every catalogue product: the "who sells what" page's matrix.
STORE_PRICES_FILE = os.path.join(CACHE_DIR, "catalog_store_prices.parquet")
# Durable daily history: one row per product per day, appended at each build
# (same day replaces itself). This is how a real multi-year series starts;
# nothing before the first snapshot is invented.
HISTORY_FILE = os.path.join(CACHE_DIR, "catalog_history.parquet")
REFRESH_H = 12
JOB_PARALLEL = 4
PER_TERM = 6  # most widely sold products kept per search word
MIN_FEEDS = 6  # ...listed by at least this many chain feeds
PROMO_PRODUCTS = 60  # products whose promotions are checked
PROMO_CHAINS = 6  # biggest chains checked per product
STORE_DEAL_MIN_OFF = 20.0  # % under typical kept as a store-level deal
# A store price counts as a confirmed bargain only when at least this many stores
# (itself included) sell the product within AGREE_BAND of that price, and it is
# no deeper than CONFIRMED_MAX_OFF under typical: a lone price far under everyone
# else's, or an 80%-off line, is far more often a typo or a clearance than a deal.
MIN_AGREE = 2
AGREE_BAND = 0.10
CONFIRMED_MAX_OFF = 55.0
HERO_MIN_AGREE = 3  # the headline bargain must be backed by at least this many stores
MAX_PRICE_AGE_DAYS = 365  # a price the store set longer ago than this is a forgotten line

TERMS: dict[str, tuple[str, ...]] = {
    "dairy": (
        "חלב",
        "גבינה",
        "קוטג'",
        "יוגורט",
        "שמנת",
        "חמאה",
        "ביצים",
        "מעדן",
        "גבינה צהובה",
        "לבנה",
    ),
    "bakery": ("לחם", "פיתות", "חלה", "לחמניות", "טורטיה"),
    "meat": ("חזה עוף", "שניצל", "נקניקיות", "סלמון", "בשר טחון", "פסטרמה", "כרעיים", "עוף", "בקר"),
    "pantry": (
        "אורז",
        "פסטה",
        "שמן",
        "סוכר",
        "קמח",
        "רוטב",
        "טחינה",
        "חומוס",
        "קטשופ",
        "קורנפלקס",
        "ממרח",
        "טונה",
        "פתיתים",
        "שימורי",
        "דבש",
        "תבלין",
        "מרק",
        "ספגטי",
        "שמן זית",
    ),
    "snacks": ("שוקולד", "במבה", "ביסלי", "עוגיות", "חטיף", "וופל", "בייגלה", "תפוצ'יפס", "קרקר", "נוטלה", "צ'יפס"),
    "drinks": ("מים מינרליים", "קולה", "מיץ", "סודה", "משקה", "נביעות", "מים"),
    "coffee": ("קפה", "תה", "נס קפה", "קפסולות"),
    "alcohol": ("יין", "בירה", "וודקה", "ערק"),
    "frozen": ("גלידה", "פיצה", "ירקות קפואים", "בצק", "שלגון"),
    "baby": ("חיתולים", "מטרנה", "מגבונים", "סימילאק"),
    "cleaning": (
        "אבקת כביסה",
        "נוזל כלים",
        "נייר טואלט",
        "מגבות נייר",
        "שקיות אשפה",
        "אקונומיקה",
        "טבליות למדיח",
        "מרכך כביסה",
    ),
    "personal": ("שמפו", "משחת שיניים", "דאודורנט", "סבון", "תחבושות", "מרכך שיער"),
}


# English for the search words above: the chains name products in Hebrew only, so a product
# is shown as "Snack · <its Hebrew name>", the word being the one it was found under.
TERM_EN: dict[str, str] = {
    "חלב": "Milk",
    "גבינה": "Cheese",
    "קוטג'": "Cottage cheese",
    "יוגורט": "Yogurt",
    "שמנת": "Cream",
    "חמאה": "Butter",
    "ביצים": "Eggs",
    "מעדן": "Dairy dessert",
    "גבינה צהובה": "Yellow cheese",
    "לבנה": "Labneh",
    "לחם": "Bread",
    "פיתות": "Pita",
    "חלה": "Challah",
    "לחמניות": "Rolls",
    "טורטיה": "Tortillas",
    "חזה עוף": "Chicken breast",
    "שניצל": "Schnitzel",
    "נקניקיות": "Sausages",
    "סלמון": "Salmon",
    "בשר טחון": "Ground beef",
    "פסטרמה": "Pastrami",
    "כרעיים": "Chicken legs",
    "אורז": "Rice",
    "פסטה": "Pasta",
    "שמן": "Cooking oil",
    "סוכר": "Sugar",
    "קמח": "Flour",
    "רוטב": "Sauce",
    "טחינה": "Tahini",
    "חומוס": "Hummus",
    "קטשופ": "Ketchup",
    "קורנפלקס": "Cornflakes",
    "ממרח": "Spread",
    "טונה": "Tuna",
    "פתיתים": "Ptitim",
    "שימורי": "Canned food",
    "דבש": "Honey",
    "תבלין": "Spices",
    "מרק": "Soup",
    "שוקולד": "Chocolate",
    "במבה": "Bamba",
    "ביסלי": "Bissli",
    "עוגיות": "Cookies",
    "חטיף": "Snack",
    "וופל": "Wafers",
    "בייגלה": "Pretzels",
    "תפוצ'יפס": "Potato chips",
    "קרקר": "Crackers",
    "מים מינרליים": "Mineral water",
    "קולה": "Cola",
    "מיץ": "Juice",
    "סודה": "Soda",
    "משקה": "Drink",
    "נביעות": "Mineral water",
    "קפה": "Coffee",
    "תה": "Tea",
    "נס קפה": "Instant coffee",
    "קפסולות": "Coffee capsules",
    "יין": "Wine",
    "בירה": "Beer",
    "וודקה": "Vodka",
    "ערק": "Arak",
    "גלידה": "Ice cream",
    "פיצה": "Pizza",
    "ירקות קפואים": "Frozen vegetables",
    "בצק": "Dough",
    "שלגון": "Ice pop",
    "חיתולים": "Diapers",
    "מטרנה": "Infant formula",
    "מגבונים": "Wipes",
    "סימילאק": "Infant formula",
    "אבקת כביסה": "Laundry powder",
    "נוזל כלים": "Dish soap",
    "נייר טואלט": "Toilet paper",
    "מגבות נייר": "Paper towels",
    "שקיות אשפה": "Trash bags",
    "אקונומיקה": "Bleach",
    "טבליות למדיח": "Dishwasher tablets",
    "מרכך כביסה": "Fabric softener",
    "שמפו": "Shampoo",
    "משחת שיניים": "Toothpaste",
    "דאודורנט": "Deodorant",
    "סבון": "Soap",
    "תחבושות": "Pads",
    "מרכך שיער": "Conditioner",
    "עוף": "Chicken",
    "בקר": "Beef",
    "ספגטי": "Spaghetti",
    "שמן זית": "Olive oil",
    "נוטלה": "Nutella",
    "צ'יפס": "Chips",
    "מים": "Water",
}


@dataclass
class Status:
    state: str = "idle"
    step: str = ""
    done: int = 0
    total: int = 0
    error: str = ""

    @property
    def progress(self) -> float:
        return self.done / self.total if self.total else 0.0


STATUS = Status()
_LOCK = threading.Lock()
_cache: dict[str, tuple[float, pd.DataFrame]] = {}


def _age_h(path: str) -> float | None:
    try:
        return (time.time() - os.path.getmtime(path)) / 3600
    except OSError:
        return None


def _retry(fn, tries: int = 3, deadline: float | None = None):
    for attempt in range(tries):
        if produce.past_deadline(deadline):
            raise OSMError("time budget used up")
        try:
            return fn()
        except OSMNotFound:
            return None
        except OSMError:
            if attempt == tries - 1 or produce.past_deadline(deadline):
                raise
            pause = 2 + attempt * 4
            if deadline is not None:
                pause = min(pause, max(0.0, deadline - time.monotonic()))
            time.sleep(pause)


# ===========================================================================
#  Build
# ===========================================================================


def _candidates(client: OSMClient, deadline: float | None = None) -> pd.DataFrame:
    tasks = [(cat, term) for cat, terms in TERMS.items() for term in terms]
    STATUS.state, STATUS.step, STATUS.done, STATUS.total = (
        "searching",
        "Finding popular products",
        0,
        len(tasks),
    )
    # When the upstream is 504ing, most terms failing early means the pass
    # cannot be saved anyway: stop instead of grinding through every term
    # (each with retries) while the jobs behind this one wait.
    gate = produce.RunGate("catalog search", deadline)

    def one(task):
        cat, term = task
        if not gate.admit(len(tasks)):
            STATUS.done += 1
            return pd.DataFrame()
        items = []
        failed = False
        complete = False
        for off in (0, 100, 200):
            try:
                res = _retry(
                    lambda off=off: client.search(term, limit=100, offset=off), deadline=deadline
                )
            except OSMError:
                failed = True
                break
            if not res or not (res.get("items") or []):
                # Empty/missing page mid-search: partial, never saved
                # over an older complete copy. A genuinely empty first
                # page is complete-but-empty and saves nothing anyway.
                complete = off == 0 and bool(res) and not res.get("has_more")
                break
            items += res.get("items") or []
            if not res.get("has_more"):
                complete = True
                break
            if off == 200:
                complete = True  # same 3-page cap data.search_products uses
        gate.note(failed)
        STATUS.done += 1
        if not failed and complete and items:
            # Save the search itself, not just the shortlist. Basket Map
            # (apps/supermarket2) is read-only and can only answer a word
            # whose search answer sits in the shared cache; this job
            # already searches every everyday word (חלב, במבה, לחם, ...)
            # but used to throw the answers away, so those words 404'd
            # there as "not collected yet". Three pages is the same cap
            # data.search_products uses, so this is the same completeness.
            # A failed/partial search is never saved over an older copy.
            D._save_search(term, None, items)
        rows = [it for it in items if int(it.get("productBarcode") or 0) >= 10_000_000]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        g = (
            df.groupby("productBarcode")
            .agg(names=("productName", list), feeds=("productName", "size"))
            .reset_index()
        )
        g["name"] = g["names"].map(D._best_name)
        g["category"] = g["name"].map(categorize)
        g = g[(g["feeds"] >= MIN_FEEDS) & (g["category"] == cat)]
        # Names that start with the word ("חלב 3%") before ones that merely
        # contain it ("שוקולד חלב"), then the most widely listed.
        g["starts"] = g["name"].str.strip().str.startswith(term)
        g = g.sort_values(["starts", "feeds"], ascending=False).head(PER_TERM)
        g["term"] = term
        return g.rename(columns={"productBarcode": "barcode"})[
            ["barcode", "name", "category", "feeds", "term"]
        ]

    with ThreadPoolExecutor(JOB_PARALLEL) as ex:
        parts = list(ex.map(one, tasks))
    gate.check(len(tasks))
    parts = [p for p in parts if not p.empty]
    if not parts:
        raise produce.IncompleteRun("catalog search found nothing, keeping the old files")
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("feeds", ascending=False).drop_duplicates("barcode", ignore_index=True)


def build(deadline: float | None = None) -> None:
    client = OSMClient(max_parallel=JOB_PARALLEL)
    cands = _candidates(client, deadline)
    STATUS.state, STATUS.step, STATUS.done, STATUS.total = (
        "pricing",
        "Pricing them at every store",
        0,
        len(cands),
    )
    priced: dict[int, D.ProductPrices] = {}
    lock = threading.Lock()
    gate = produce.RunGate("catalog pricing", deadline)

    def price_one(bc: int):
        if not gate.admit(len(cands)):
            with lock:
                STATUS.done += 1
            return
        try:
            raw = _retry(lambda: client.cross_chain(int(bc)), deadline=deadline)
            gate.note(False)
        except OSMError:
            gate.note(True)
            raw = None
        pp = D.prices_from_raw(int(bc), raw) if raw else None
        if pp is not None and not pp.empty and len(pp.stores) >= 30 and isinstance(raw, dict):
            # Same reason as the search save above: keep the cross-chain
            # answer this job already fetched, so Basket Map can open the
            # product page instead of "not collected yet". _disk_write
            # refuses in read-only mode, so this cannot rejuvenate a copy.
            D._disk_write(f"xchain_{int(bc)}.json", raw)
        with lock:
            if pp is not None and not pp.empty and len(pp.stores) >= 30:
                priced[int(bc)] = pp
            STATUS.done += 1

    with ThreadPoolExecutor(JOB_PARALLEL) as ex:
        list(ex.map(price_one, cands["barcode"].astype(int)))
    gate.check(len(cands))
    if not priced:
        raise produce.IncompleteRun("catalog pricing found nothing, keeping the old files")

    meta = cands.set_index("barcode")
    products, store_deals, banners, store_prices = [], [], [], []
    for bc, pp in priced.items():
        s = pp.stores
        store_prices.append(
            pd.DataFrame(
                {
                    "barcode": np.int64(bc),
                    "store_id": s["store_id"].astype(str),
                    "chain_id": s["chain_id"].astype(str),
                    "price": s["price"].astype("float32"),
                }
            )
        )
        cheapest = s.iloc[0]
        products.append(
            {
                "barcode": bc,
                "name": meta.at[bc, "name"] or pp.name,
                "category": meta.at[bc, "category"],
                "term": meta.at[bc, "term"],
                "stores": int(s["store_id"].nunique()),
                "banners": int(s["banner"].nunique()),
                "typical": pp.typical,
                "min": float(s["price"].min()),
                "max": float(s["price"].max()),
                "p10": float(s["price"].quantile(0.1)),
                "cheapest_banner": cheapest["banner"],
                "cheapest_store": cheapest["store_name"],
                "cheapest_city": cheapest["city"],
            }
        )
        cut = s[s["price"] <= pp.typical * (1 - STORE_DEAL_MIN_OFF / 100)]
        for r in cut.itertuples():
            store_deals.append(
                {
                    "barcode": bc,
                    "store_id": r.store_id,
                    "chain_id": r.chain_id,
                    "price": r.price,
                    "typical": pp.typical,
                    "last_changed": r.last_changed,
                }
            )
        for r in pp.chains.itertuples():
            banners.append(
                {
                    "barcode": bc,
                    "banner": r.banner,
                    "brand": r.brand,
                    "stores": r.stores,
                    "median": r.median,
                    "min": r.min,
                    "typical": pp.typical,
                    "vs_typical": r.vs_typical,
                }
            )

    prod_df = pd.DataFrame(products)
    top = prod_df.sort_values("stores", ascending=False).head(PROMO_PRODUCTS)["barcode"].tolist()
    STATUS.state, STATUS.step, STATUS.done, STATUS.total = (
        "promotions",
        "Checking chains' promotions",
        0,
        len(top),
    )

    def promo_fetch(barcode: int, chain_id: str) -> list[dict]:
        # product_promotions treats a raised OSMError as "no deals at this chain"
        res = _retry(lambda: client.promotions(barcode, chain_id=chain_id), deadline=deadline)
        return (res or {}).get("promotions") or []

    promo_rows = []
    promo_failed = promo_asked = 0
    promo_stopped = False
    for bc in top:
        # Promotions are the add-on stage: if the budget is used up or most
        # lookups are failing, stop here and keep the old promotions file
        # rather than sink the products and prices already collected.
        if produce.past_deadline(deadline) or (
            promo_asked >= 48 and promo_failed > produce.BREAKER_FAILED_SHARE * promo_asked
        ):
            promo_stopped = True
            log.warning(
                "promotions: stopping early (%d of %d lookups failed)",
                promo_failed,
                promo_asked,
            )
            break
        try:
            pr = D.product_promotions(
                priced[bc], max_chains=PROMO_CHAINS, fetch=promo_fetch, workers=JOB_PARALLEL
            )
        except Exception:  # one bad product shouldn't sink the scan
            log.exception("promotions for %s", bc)
            pr = pd.DataFrame()
        promo_failed += pr.attrs.get("failed", 0)
        promo_asked += pr.attrs.get("asked", 0)
        if not pr.empty:
            pr = pr[pr["item_deal"]].copy()
            pr["barcode"] = bc
            pr["typical"] = priced[bc].typical
            promo_rows.append(pr)
        STATUS.done += 1

    os.makedirs(CACHE_DIR, exist_ok=True)
    _write(pd.DataFrame(store_deals), STORE_DEALS_FILE)
    _write(pd.DataFrame(banners), BANNERS_FILE)
    if store_prices:
        _write(pd.concat(store_prices, ignore_index=True), STORE_PRICES_FILE)
    promos = pd.concat(promo_rows, ignore_index=True) if promo_rows else pd.DataFrame()
    if not promos.empty:
        promos["ends"] = pd.to_datetime(promos["ends"], utc=True, errors="coerce")
    if (not promo_stopped and promo_failed <= produce.MAX_FAILED_SHARE * promo_asked) or (
        not os.path.exists(PROMOS_FILE)
    ):
        _write(promos, PROMOS_FILE)
    else:
        log.warning("promotions: %d of %d lookups failed, keeping the old file",
                    promo_failed, promo_asked)
    _write(prod_df, PRODUCTS_FILE)
    try:
        append_history(prod_df)
    except Exception:
        log.exception("catalog history snapshot failed; catalogue itself is saved")
    _cache.clear()
    log.info(
        "catalog: %d products, %d store deals, %d promotions",
        len(prod_df),
        len(store_deals),
        len(promos),
    )


def _write(df: pd.DataFrame, path: str) -> None:
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def refresh(force: bool = False, deadline: float | None = None) -> None:
    if not _LOCK.acquire(blocking=False):
        return
    try:
        age = _age_h(PRODUCTS_FILE)
        if force or age is None or age > REFRESH_H:
            build(deadline)
        STATUS.state, STATUS.error = "idle", ""
    except Exception as exc:
        log.exception("catalog refresh failed")
        STATUS.state, STATUS.error = "error", str(exc)
    finally:
        _LOCK.release()


def is_building() -> bool:
    return _LOCK.locked()


def built_age() -> float | None:
    return _age_h(PRODUCTS_FILE)


# ===========================================================================
#  Reading
# ===========================================================================


def _read(path: str) -> pd.DataFrame:
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return pd.DataFrame()
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    df = pd.read_parquet(path)
    _cache[path] = (mtime, df)
    return df


def products() -> pd.DataFrame:
    df = _read(PRODUCTS_FILE)
    if df.empty:
        return df
    df = df.copy()
    df["order"] = df["category"].map(CATEGORY_ORDER)
    return df.sort_values(["order", "stores"], ascending=[True, False], ignore_index=True)


def search_catalogue(term: str, limit: int = 20) -> pd.DataFrame:
    """Instant matches from the collected catalogue: no upstream call.

    The typed search asks every chain and can take a minute on a cold
    cache; everyday words are already collected and priced here, so the
    page can answer at once and offer the wide search as a choice.
    Names starting with the term first, then most widely sold."""
    term = " ".join(str(term or "").split())
    df = products()
    if not term or df.empty or "name" not in df.columns:
        return pd.DataFrame()
    names = df["name"].fillna("").astype(str)
    hit = df[names.str.contains(term, case=False, regex=False)].copy()
    if hit.empty:
        return hit
    hit["_starts"] = names.loc[hit.index].str.lower().str.startswith(term.lower())
    sort_cols = ["_starts"] + (["stores"] if "stores" in hit.columns else [])
    hit = hit.sort_values(sort_cols, ascending=False, ignore_index=True)
    return hit.drop(columns=["_starts"]).head(limit)


def store_price_rows(barcode: int) -> pd.DataFrame:
    """Every store's collected price for one catalogue product
    (store_id, chain_id, price); empty when the product is not in the
    catalogue. Lets the read-only API answer "price at this store" for
    catalogue products whose full cross-chain answer is not saved."""
    df = _read(STORE_PRICES_FILE)
    if df.empty or "barcode" not in df.columns:
        return pd.DataFrame()
    return df[df["barcode"].astype("int64") == int(barcode)].reset_index(drop=True)


def _agreeing_stores(df: pd.DataFrame) -> pd.Series:
    """Per row: how many stores sell the same product within AGREE_BAND of its
    price (itself included)."""
    out = pd.Series(1, index=df.index, dtype="int64")
    for _, g in df.groupby("barcode"):
        p = np.sort(g["price"].to_numpy(dtype=float))
        lo = np.searchsorted(p, g["price"].to_numpy(dtype=float) * (1 - AGREE_BAND), side="left")
        hi = np.searchsorted(p, g["price"].to_numpy(dtype=float) * (1 + AGREE_BAND), side="right")
        out.loc[g.index] = hi - lo
    return out


def store_deals() -> pd.DataFrame:
    """Store prices well under the product's national typical price, from feeds
    that are still publishing. `confirmed` marks the ones other stores back up."""
    deals = _read(STORE_DEALS_FILE)
    prods = _read(PRODUCTS_FILE)
    if deals.empty or prods.empty:
        return pd.DataFrame()
    st = D.stores_df()[
        [
            "store_id",
            "store_name",
            "address",
            "city",
            "city_en",
            "store_en",
            "area_id",
            "brand",
            "banner",
            "feed_at",
            "products",
        ]
    ]
    df = deals.merge(st, on="store_id", how="left").merge(
        prods[["barcode", "name", "category", "stores", "term"]], on="barcode", how="left"
    )
    df["name_en"] = df["term"].map(TERM_EN).fillna("")
    ch = D.chains_df().set_index("chain_id")
    df["banner"] = df["banner"].fillna(df["chain_id"].map(ch["banner"]))
    df["brand"] = df["brand"].fillna(df["chain_id"].map(ch["brand"]))
    df = df[df["chain_id"].map(ch["is_live"]).fillna(False).astype(bool)].reset_index(drop=True)
    df["off"] = (1 - df["price"] / df["typical"]) * 100
    df["save"] = df["typical"] - df["price"]
    df["agree"] = _agreeing_stores(df)
    recent = df["last_changed"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(
        days=MAX_PRICE_AGE_DAYS
    )
    df["confirmed"] = (df["agree"] >= MIN_AGREE) & (df["off"] <= CONFIRMED_MAX_OFF) & recent
    return df.sort_values("off", ascending=False, ignore_index=True)


def banner_deals(min_off: float = 10.0) -> pd.DataFrame:
    """Banners whose usual price for a product is well under the national
    typical price."""
    b = _read(BANNERS_FILE)
    prods = _read(PRODUCTS_FILE)
    if b.empty or prods.empty:
        return pd.DataFrame()
    b = b.merge(prods[["barcode", "name", "category", "term"]], on="barcode", how="left")
    b["name_en"] = b["term"].map(TERM_EN).fillna("")
    b["banner"] = b["banner"].replace(D.ALIASES)
    live = set(D.chains_df().loc[lambda c: c["is_live"], "banner"])
    b = b[(b["vs_typical"] <= -min_off) & (b["stores"] >= 3) & b["banner"].isin(live)].copy()
    b["off"] = -b["vs_typical"]
    return b.sort_values("off", ascending=False, ignore_index=True)


def promo_deals() -> pd.DataFrame:
    p = _read(PROMOS_FILE)
    prods = _read(PRODUCTS_FILE)
    if p.empty or prods.empty:
        return pd.DataFrame()
    p = p.merge(prods[["barcode", "name", "category", "term"]], on="barcode", how="left")
    p["name_en"] = p["term"].map(TERM_EN).fillna("")
    ch = D.chains_df().set_index("chain_id")
    p["banner"] = p["chain_id"].map(ch["banner"]).fillna(p["banner"].replace(D.ALIASES))
    p = p[p["chain_id"].map(ch["is_live"]).fillna(False).astype(bool)]
    p = p[p["ends"].isna() | (p["ends"] >= pd.Timestamp.now(tz="UTC"))].copy()
    p["off_typical"] = (1 - p["per_unit"] / p["typical"]) * 100
    return p.sort_values("saving_pct", ascending=False, ignore_index=True)


def append_history(prod_df: pd.DataFrame, day=None) -> int:
    """Append today's catalogue snapshot to the durable history file.
    One row per barcode per day; re-running the same day replaces it."""
    if prod_df is None or prod_df.empty:
        return 0
    today = pd.Timestamp(day or pd.Timestamp.now(tz="Asia/Jerusalem").date())
    cols = [c for c in ("barcode", "name", "category", "stores", "banners",
                        "typical", "min", "max") if c in prod_df.columns]
    snap = prod_df[cols].copy()
    snap["date"] = today
    old = _read(HISTORY_FILE)
    if not old.empty and "date" in old.columns:
        old = old[pd.to_datetime(old["date"]) != today]
        snap = pd.concat([old, snap], ignore_index=True)
    _write(snap.sort_values(["date", "barcode"], ignore_index=True), HISTORY_FILE)
    return len(prod_df)


def history(barcode: int | None = None) -> pd.DataFrame:
    """Our own daily catalogue snapshots (empty until the first build after
    this shipped). Optionally one product only."""
    df = _read(HISTORY_FILE)
    if df.empty:
        return df
    if barcode is not None and "barcode" in df.columns:
        df = df[df["barcode"].astype("int64") == int(barcode)]
    return df.sort_values("date", ignore_index=True) if "date" in df else df


def store_prices() -> pd.DataFrame:
    """Every store's collected price for every catalogue product."""
    return _read(STORE_PRICES_FILE)


__all__ = [
    "STATUS",
    "refresh",
    "products",
    "search_catalogue",
    "store_deals",
    "banner_deals",
    "promo_deals",
    "is_building",
    "built_age",
    "np",
]
