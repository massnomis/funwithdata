"""Meat & cheese: beef and cheese priced per kilo, banner by banner.

Products come from searching the chains' product names for beef and cheese
words. A product is kept only when its pack size is known in kilos (weighed
items, or packs given in grams or kilos), so every price is per kilo.

Banners are compared on the same products. For each product, a banner's
median per-kilo price is set against the national median for that product;
a banner's index is 100 plus its average gap across the products it sells.
So a banner that stocks only the dearest cuts can't look cheap just because
it sells fewer products.

Pure logic apart from the two loaders at the bottom; no Streamlit here.
"""

from __future__ import annotations

from collections.abc import Iterable

import data as D
import pandas as pd
from data import ProductPrices
from produce import _basis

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
) -> dict[int, float]:
    """barcode -> kilos in one pack, for the most widely listed matching products."""
    kilos: dict[int, float] = {}
    for term in search:
        feeds: dict[int, int] = {}
        pack: dict[int, float] = {}
        for item in D.raw_search_items(term):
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
