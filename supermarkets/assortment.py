"""
Who sells what: a stores-by-items matrix and a profile of every chain and store.

Reads only what the background jobs already build, so it makes no API calls:

* the aisle catalogue (catalog.py): the most widely sold products in every aisle
  and every store's price for each (catalog_store_prices.parquet). Until the first
  catalogue build that writes that file, each banner's summary per product
  (catalog_banners.parquet) stands in, and store profiles use produce only;
* the produce prices (produce.py): fruit and vegetables at every store, the
  everyday variety of each at each chain.

Per banner (one store format of a chain, such as Shufersal Deal):

* coverage: the share of the banner's stores that list an item. A banner sells an
  item when at least CARRY_SHARE of its stores list it;
* price level: the trimmed mean (TRIM off each end), over the items it sells, of
  its median price against the item's typical (all-store median) price. A mean,
  not a median, because many products cost the same everywhere and a median snaps
  to 0. A price outside COMPARABLE of typical is most likely a different product
  under the same name (a cabbage salad for a cabbage) and is left out of every
  price figure. DISCOUNT_AT and PREMIUM_AT split discount, mid-priced and premium;
* range: the share of all compared items it sells, labelled by RANGE_LABELS;
* strong and thin aisles: aisles it covers much more or much less fully than the
  average banner;
* cheap and dear aisles: aisles where its prices sit well under or over its own
  overall level.

Per store: the same price level and range from the store's own prices, and how the
store compares with its banner, item by item against the banner's median price.

Pure pandas. The page is views/assortment.py. `python assortment.py` prints the
chain profiles and the summary of how chains differ from the cached data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from categories import CATEGORY_LABEL, CATEGORY_ORDER, PRODUCE_BY_KEY

CARRY_SHARE = 0.5  # a banner sells an item when at least half its stores list it
MIN_ITEMS = 20  # items a banner or store must sell for a price level
MIN_AISLE_ITEMS = 3  # items a banner must sell in an aisle for that aisle's price level
MIN_PROFILE_STORES = 3  # banners smaller than this are profiled but left out of rankings
DISCOUNT_AT = -4.0  # price level (% vs typical) at or under which a banner is discount
PREMIUM_AT = 4.0  # ...and at or over which it is premium
STRONG_GAP = 0.20  # an aisle is a strength when the banner sells this much more of it than average
THIN_GAP = 0.30  # ...and thin when it sells this much less
AISLE_PRICE_GAP = 5.0  # points under / over its own level for a cheap / dear aisle
STORE_PRICE_GAP = (
    3.0  # % from its banner's prices, item by item, for a store to count as cheaper / dearer
)
RANGE_LABELS = (
    (0.75, "Full range"),
    (0.5, "Wide range"),
    (0.25, "Limited range"),
    (0.0, "Narrow range"),
)
TIERS = ("Discount", "Mid-priced", "Premium")
COMPARABLE = (-60.0, 150.0)  # % vs typical; outside this it is likely a different product
TRIM = 0.1  # share trimmed off each end before averaging a price level


def _level(vs) -> float:
    """Trimmed mean of % against typical, ignoring missing values."""
    v = pd.Series(vs, dtype=float).dropna().sort_values()
    if v.empty:
        return np.nan
    k = int(len(v) * TRIM)
    if k and len(v) > 2 * k:
        v = v.iloc[k : len(v) - k]
    return float(v.mean())


def _comparable(vs: pd.Series) -> pd.Series:
    """vs with prices that are likely a different product set to NaN."""
    return vs.where(vs.between(*COMPARABLE))


# ---------------------------------------------------------------------------
#  Inputs
# ---------------------------------------------------------------------------


@dataclass
class Inputs:
    """Everything the matrix is built from, already joined to the store directory.

    items:  item_id, item, he, category, typical
    prices: one row per store and item (store_id, banner, brand, city, city_en,
            store_name, item_id, price); may be empty
    banner_items: one row per banner and item when store prices are missing for
            part of the catalogue (banner, brand, item_id, n, median)
    listings: products listed per store by each banner's feed (banner -> number)
    """

    items: pd.DataFrame
    prices: pd.DataFrame
    banner_items: pd.DataFrame = field(default_factory=pd.DataFrame)
    listings: dict[str, float] = field(default_factory=dict)


def _catalog_items(products: pd.DataFrame, term_en: dict[str, str]) -> pd.DataFrame:
    if products.empty:
        return pd.DataFrame(columns=["item_id", "item", "he", "category", "typical"])
    p = products.copy()
    en = p["term"].map(term_en).fillna("Product")
    he = p["name"].astype(str).str.strip()
    return pd.DataFrame(
        {
            "item_id": "p:" + p["barcode"].astype("int64").astype(str),
            "item": en + " · " + he.str.slice(0, 30),
            "he": he,
            "category": p["category"].astype(str),
            "typical": p["typical"].astype(float),
        }
    )


def _produce_items(std: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Items and store rows for fresh produce, from produce.main_basis(standard())."""
    if std.empty:
        return pd.DataFrame(), pd.DataFrame()
    typical = std.groupby("key")["price"].median()
    items = pd.DataFrame(
        {
            "item_id": "f:" + typical.index.astype(str),
            "item": [PRODUCE_BY_KEY[k].label if k in PRODUCE_BY_KEY else k for k in typical.index],
            "he": [PRODUCE_BY_KEY[k].he if k in PRODUCE_BY_KEY else "" for k in typical.index],
            "category": [
                PRODUCE_BY_KEY[k].kind if k in PRODUCE_BY_KEY else "fruit" for k in typical.index
            ],
            "typical": typical.to_numpy(dtype=float),
        }
    )
    rows = std.assign(item_id="f:" + std["key"].astype(str))
    return items, rows


_STORE_COLS = ["store_id", "banner", "brand", "city", "city_en", "store_name"]


def assemble(
    *,
    products: pd.DataFrame,
    term_en: dict[str, str],
    store_prices: pd.DataFrame,
    banner_summary: pd.DataFrame,
    produce_std: pd.DataFrame,
    stores: pd.DataFrame,
    chains: pd.DataFrame,
) -> Inputs:
    """Join the job outputs into Inputs. `stores` and `chains` are data.stores_df()
    and data.chains_df(); only live feeds are kept."""
    cat_items = _catalog_items(products, term_en)
    fresh_items, fresh_rows = _produce_items(produce_std)
    items = pd.concat([cat_items, fresh_items], ignore_index=True)
    items = items.dropna(subset=["typical"]).drop_duplicates("item_id", ignore_index=True)

    live_chains = set(chains.loc[chains["is_live"].astype(bool), "chain_id"])
    by_chain = chains.set_index("chain_id")
    directory = stores[[c for c in _STORE_COLS if c in stores.columns]].drop_duplicates("store_id")

    parts = []
    if not store_prices.empty and not cat_items.empty:
        sp = store_prices[store_prices["chain_id"].isin(live_chains)].copy()
        sp["item_id"] = "p:" + sp["barcode"].astype("int64").astype(str)
        sp = sp[sp["item_id"].isin(cat_items["item_id"])]
        parts.append(sp[["store_id", "chain_id", "item_id", "price"]])
    if not fresh_rows.empty:
        fr = fresh_rows[fresh_rows["chain_id"].isin(live_chains)]
        parts.append(fr[["store_id", "chain_id", "item_id", "price"]])
    if parts:
        prices = pd.concat(parts, ignore_index=True)
        prices["store_id"] = prices["store_id"].astype(str)
        prices = prices.merge(directory, on="store_id", how="left")
        for col in ("banner", "brand"):
            prices[col] = prices[col].fillna(prices["chain_id"].map(by_chain[col]))
        for col in ("city", "city_en", "store_name"):
            prices[col] = prices[col].fillna("") if col in prices else ""
        prices["price"] = prices["price"].astype(float)
        prices = prices[prices["price"] > 0].dropna(subset=["banner"])
        # One price per store and item (a store listing two varieties keeps the cheaper).
        prices = prices.sort_values("price").drop_duplicates(["store_id", "item_id"])
        prices = prices.drop(columns=["chain_id"]).reset_index(drop=True)
    else:
        prices = pd.DataFrame(columns=[*_STORE_COLS, "item_id", "price"])

    banner_items = pd.DataFrame()
    if store_prices.empty and not banner_summary.empty and not cat_items.empty:
        b = banner_summary.copy()
        live_banners = set(chains.loc[chains["is_live"].astype(bool), "banner"])
        b = b[b["banner"].isin(live_banners)]
        b["item_id"] = "p:" + b["barcode"].astype("int64").astype(str)
        banner_items = b.rename(columns={"stores": "n"})[
            ["banner", "brand", "item_id", "n", "median"]
        ]

    listings = (
        chains[chains["is_live"].astype(bool)]
        .groupby("banner")["per_store"]
        .max()
        .dropna()
        .to_dict()
        if "per_store" in chains
        else {}
    )
    return Inputs(items=items, prices=prices, banner_items=banner_items, listings=listings)


# ---------------------------------------------------------------------------
#  The matrix
# ---------------------------------------------------------------------------


def banner_item_matrix(inp: Inputs) -> pd.DataFrame:
    """One row per banner and item it lists anywhere: stores listing it (n), the
    banner's pricing stores (banner_stores), coverage, median price, typical and
    vs (% against typical), sells (coverage >= CARRY_SHARE)."""
    p = inp.prices
    rows = []
    if not p.empty:
        g = (
            p.groupby(["banner", "item_id"])
            .agg(brand=("brand", "first"), n=("store_id", "nunique"), median=("price", "median"))
            .reset_index()
        )
        rows.append(g)
    if not inp.banner_items.empty:
        have = set(rows[0]["item_id"]) if rows else set()
        rows.append(inp.banner_items[~inp.banner_items["item_id"].isin(have)])
    if not rows:
        return pd.DataFrame(
            columns=[
                "banner",
                "brand",
                "item_id",
                "n",
                "median",
                "banner_stores",
                "coverage",
                "typical",
                "vs",
                "sells",
            ]
        )
    m = pd.concat(rows, ignore_index=True)
    # A banner's pricing stores: those listing at least one compared item. Where only
    # per-banner summaries exist, the most stores listing any one item stands in.
    sizes = p.groupby("banner")["store_id"].nunique() if not p.empty else pd.Series(dtype=float)
    widest = m.groupby("banner")["n"].max()
    m["banner_stores"] = m["banner"].map(sizes).fillna(0)
    m["banner_stores"] = np.maximum(m["banner_stores"], m["banner"].map(widest)).astype(int)
    m["coverage"] = (m["n"] / m["banner_stores"]).clip(upper=1.0)
    m = m.merge(inp.items[["item_id", "item", "category", "typical"]], on="item_id", how="inner")
    m["vs"] = _comparable((m["median"] / m["typical"] - 1) * 100)
    m["sells"] = m["coverage"] >= CARRY_SHARE
    return m.reset_index(drop=True)


def aisle_matrix(m: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """One row per banner and aisle: share of the aisle's items it sells (share),
    items sold, items in the aisle, and its price level there (level, needs
    MIN_AISLE_ITEMS)."""
    if m.empty:
        return pd.DataFrame()
    total = items.groupby("category")["item_id"].nunique().rename("aisle_items")
    sold = m[m["sells"]]
    g = (
        sold.groupby(["banner", "category"])
        .agg(sold=("item_id", "nunique"), priced=("vs", "count"), level=("vs", _level))
        .reset_index()
    )
    banners = m[["banner", "brand"]].drop_duplicates("banner")
    full = banners.merge(total.reset_index(), how="cross")
    a = full.merge(g, on=["banner", "category"], how="left")
    a["sold"] = a["sold"].fillna(0).astype(int)
    a["share"] = a["sold"] / a["aisle_items"]
    a.loc[a["priced"].fillna(0) < MIN_AISLE_ITEMS, "level"] = np.nan
    a = a.drop(columns="priced")
    a["aisle"] = a["category"].map(CATEGORY_LABEL).fillna(a["category"])
    a["order"] = a["category"].map(CATEGORY_ORDER).fillna(99)
    return a.sort_values(["banner", "order"], ignore_index=True)


# ---------------------------------------------------------------------------
#  Profiles
# ---------------------------------------------------------------------------


def tier(level: float) -> str:
    if not np.isfinite(level):
        return "Not enough items"
    if level <= DISCOUNT_AT:
        return "Discount"
    if level >= PREMIUM_AT:
        return "Premium"
    return "Mid-priced"


def range_label(breadth: float) -> str:
    for floor, label in RANGE_LABELS:
        if breadth >= floor:
            return label
    return RANGE_LABELS[-1][1]


def _names(keys: list[str]) -> str:
    labels = [CATEGORY_LABEL.get(k, k).lower() for k in keys]
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " and " + labels[-1]


def _pct(v: float) -> str:
    if round(abs(v)) == 0:
        return "at"
    return f"{abs(v):.0f}% {'under' if v < 0 else 'over'}"


def signed(v: float) -> str:
    """+5%, -3% or 0%, never -0%."""
    if v is None or not np.isfinite(v):
        return "–"
    r = round(v)
    return "0%" if r == 0 else f"{r:+.0f}%"


def banner_profiles(m: pd.DataFrame, aisles: pd.DataFrame, inp: Inputs) -> pd.DataFrame:
    """One row per banner: footprint, price level and tier, range, aisles it is
    strong or thin in, aisles where it is cheap or dear for itself, and a one-
    paragraph description."""
    if m.empty:
        return pd.DataFrame()
    n_items = inp.items["item_id"].nunique()
    sold = m[m["sells"]]
    base = m.groupby("banner").agg(brand=("brand", "first"), stores=("banner_stores", "max"))
    base["sold"] = (
        sold.groupby("banner")["item_id"].nunique().reindex(base.index).fillna(0).astype(int)
    )
    base["breadth"] = base["sold"] / n_items if n_items else 0.0
    base["level"] = sold.groupby("banner")["vs"].agg(_level).reindex(base.index)
    base["level_items"] = (
        sold.groupby("banner")["vs"].count().reindex(base.index).fillna(0).astype(int)
    )
    base.loc[base["level_items"] < MIN_ITEMS, "level"] = np.nan
    base["listings"] = base.index.map(inp.listings)
    if not inp.prices.empty:
        towns = inp.prices[inp.prices["city"].astype(str) != ""].groupby("banner")["city"].nunique()
        base["towns"] = towns.reindex(base.index).fillna(0).astype(int)
    else:
        base["towns"] = 0
    base["tier"] = base["level"].map(tier)
    base["range"] = base["breadth"].map(range_label)

    big = base[base["stores"] >= MIN_PROFILE_STORES].index
    avg_share = aisles[aisles["banner"].isin(big)].groupby("category")["share"].mean()
    strong, thin, cheap, dear = {}, {}, {}, {}
    for banner, g in aisles.groupby("banner"):
        g = g.set_index("category")
        gap = g["share"] - avg_share.reindex(g.index).fillna(g["share"])
        s = gap[(gap >= STRONG_GAP) & (g["share"] >= 0.5)].sort_values(ascending=False)
        t = gap[(gap <= -THIN_GAP)].sort_values()
        strong[banner] = s.index.tolist()[:3]
        thin[banner] = t.index.tolist()[:3]
        own = base.at[banner, "level"]
        lv = g["level"].dropna()
        if np.isfinite(own) and not lv.empty:
            cheap[banner] = lv[lv <= own - AISLE_PRICE_GAP].sort_values().index.tolist()[:2]
            dear[banner] = (
                lv[lv >= own + AISLE_PRICE_GAP].sort_values(ascending=False).index.tolist()[:2]
            )
        else:
            cheap[banner], dear[banner] = [], []
    base["strong"] = base.index.map(lambda b: strong.get(b, []))
    base["thin"] = base.index.map(lambda b: thin.get(b, []))
    base["cheap_aisles"] = base.index.map(lambda b: cheap.get(b, []))
    base["dear_aisles"] = base.index.map(lambda b: dear.get(b, []))
    base["ranked"] = base["stores"] >= MIN_PROFILE_STORES
    out = base.reset_index()
    out["summary"] = [describe_banner(r) for r in out.to_dict("records")]
    return out.sort_values(["ranked", "stores"], ascending=False, ignore_index=True)


def describe_banner(r: dict) -> str:
    """One paragraph, plain words, from a banner_profiles row."""
    parts = []
    lv = r.get("level")
    if lv is not None and np.isfinite(lv):
        where = f"about {_pct(lv)}" if abs(lv) >= 1 else "right at"
        parts.append(f"{r['tier']}: its usual price is {where} the typical price.")
    else:
        parts.append("Too few of the compared items to judge its prices.")
    rng = f"{r['range']}: it sells {r['breadth'] * 100:.0f}% of the compared items"
    if r.get("listings") and np.isfinite(r["listings"]):
        rng += f", and its feed lists about {r['listings']:,.0f} products a store"
    parts.append(rng + ".")
    if r["strong"]:
        parts.append(f"Stocks more {_names(r['strong'])} than most banners.")
    if r["thin"]:
        parts.append(f"Thin on {_names(r['thin'])}.")
    if r["cheap_aisles"]:
        parts.append(f"Cheapest for itself in {_names(r['cheap_aisles'])}.")
    if r["dear_aisles"]:
        parts.append(f"Dearest for itself in {_names(r['dear_aisles'])}.")
    return " ".join(parts)


def store_profiles(
    inp: Inputs, banners: pd.DataFrame, m: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per store: items listed, range against its banner's usual store,
    price level against typical, and against its banner (vs_banner: item by item
    against the banner's median price for that item)."""
    p = inp.prices
    if p.empty:
        return pd.DataFrame()
    n_items = inp.items["item_id"].nunique()
    d = p.merge(inp.items[["item_id", "typical"]], on="item_id", how="inner")
    d["vs"] = _comparable((d["price"] / d["typical"] - 1) * 100)
    if m is None:
        m = banner_item_matrix(inp)
    bm = m[["banner", "item_id", "median"]].rename(columns={"median": "banner_median"})
    d = d.merge(bm, on=["banner", "item_id"], how="left")
    d["vs_b"] = (d["price"] / d["banner_median"] - 1) * 100
    d.loc[d["vs"].isna(), "vs_b"] = np.nan
    s = (
        d.groupby("store_id")
        .agg(
            banner=("banner", "first"),
            brand=("brand", "first"),
            store_name=("store_name", "first"),
            city=("city", "first"),
            city_en=("city_en", "first"),
            listed=("item_id", "nunique"),
            priced=("vs", "count"),
            level=("vs", _level),
            vs_banner=("vs_b", _level),
        )
        .reset_index()
    )
    s.loc[s["priced"] < MIN_ITEMS, ["level", "vs_banner"]] = np.nan
    s = s.drop(columns="priced")
    s["breadth"] = s["listed"] / n_items if n_items else 0.0
    usual = s.groupby("banner").agg(banner_listed=("listed", "median"))
    s = s.merge(usual, on="banner", how="left")
    s["range_vs_banner"] = s["listed"] / s["banner_listed"] - 1
    s["tier"] = s["level"].map(tier)
    s["summary"] = [describe_store(r) for r in s.to_dict("records")]
    return s.sort_values(["banner", "level"], ignore_index=True)


def describe_store(r: dict) -> str:
    bits = []
    lv, vb = r.get("level"), r.get("vs_banner")
    if lv is None or not np.isfinite(lv):
        return f"Lists {r['listed']} of the compared items, too few to judge its prices."
    bits.append(
        f"Prices about {_pct(lv)} typical" if abs(lv) >= 1 else "Prices at the typical level"
    )
    if vb is not None and np.isfinite(vb):
        if vb <= -STORE_PRICE_GAP:
            bits.append(f"cheaper than most {r['banner']} stores")
        elif vb >= STORE_PRICE_GAP:
            bits.append(f"dearer than most {r['banner']} stores")
        else:
            bits.append("in line with its banner")
    rv = r.get("range_vs_banner")
    if rv is not None and np.isfinite(rv):
        if rv >= 0.15:
            bits.append("a bigger range than its banner's usual store")
        elif rv <= -0.15:
            bits.append("a smaller range than its banner's usual store")
    return "; ".join(bits) + "."


def item_reach(m: pd.DataFrame, banners: pd.DataFrame) -> pd.DataFrame:
    """Per item: how many ranked banners sell it, and which are cheapest and dearest."""
    if m.empty or banners.empty:
        return pd.DataFrame()
    ranked = set(banners.loc[banners["ranked"], "banner"])
    s = m[m["sells"] & m["banner"].isin(ranked) & m["vs"].notna()]
    if s.empty:
        return pd.DataFrame()
    g = s.sort_values("vs").groupby("item_id")
    out = g.agg(
        item=("item", "first"),
        category=("category", "first"),
        banners=("banner", "nunique"),
        cheapest=("banner", "first"),
        dearest=("banner", "last"),
        spread=("vs", lambda v: float(v.max() - v.min())),
    ).reset_index()
    out["reach"] = out["banners"] / max(len(ranked), 1)
    return out.sort_values("reach", ignore_index=True)


# ---------------------------------------------------------------------------
#  How the chains differ
# ---------------------------------------------------------------------------


def _list(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def differences(banners: pd.DataFrame, aisles: pd.DataFrame, stores: pd.DataFrame) -> list[str]:
    """Plain sentences on how the banners differ, for the page and the report."""
    out: list[str] = []
    if banners.empty:
        return out
    r = banners[banners["ranked"]]
    priced = r.dropna(subset=["level"]).sort_values("level")
    if len(priced) >= 2:
        k = min(3, len(priced) // 2)
        lo, hi = priced.head(k), priced.tail(k).iloc[::-1]
        out.append(
            "Cheapest overall: "
            + _list(
                [f"{b} ({_pct(v)} typical)" for b, v in zip(lo["banner"], lo["level"], strict=True)]
            )
            + "."
        )
        small = banners[~banners["ranked"]].dropna(subset=["level"])
        small = small[small["level"] < lo["level"].iloc[0]].sort_values("level")
        if not small.empty:
            out.append(
                f"Banners with fewer than {MIN_PROFILE_STORES} stores are left out of these "
                "rankings; of those, "
                + _list(
                    [
                        f"{b} ({_pct(v)} typical)"
                        for b, v in zip(small["banner"][:3], small["level"][:3], strict=True)
                    ]
                )
                + " "
                + ("is" if len(small[:3]) == 1 else "are")
                + " cheaper still."
            )
        out.append(
            "Dearest overall: "
            + _list(
                [f"{b} ({_pct(v)} typical)" for b, v in zip(hi["banner"], hi["level"], strict=True)]
            )
            + "."
        )
        counts = priced["tier"].value_counts()
        out.append(
            f"By price level, {len(priced)} banners split into {counts.get('Discount', 0)} discount, "
            f"{counts.get('Mid-priced', 0)} mid-priced and {counts.get('Premium', 0)} premium."
        )
    wide = r.sort_values("breadth", ascending=False)
    if len(wide) >= 2:
        k = min(3, len(wide) // 2)
        top, low = wide.head(k), wide.tail(k).iloc[::-1]
        out.append(
            "Widest range: "
            + _list(
                [
                    f"{b} ({v * 100:.0f}% of items)"
                    for b, v in zip(top["banner"], top["breadth"], strict=True)
                ]
            )
            + ". Narrowest: "
            + _list(
                [
                    f"{b} ({v * 100:.0f}%)"
                    for b, v in zip(low["banner"], low["breadth"], strict=True)
                ]
            )
            + "."
        )
    spec = r[r["strong"].map(len) > 0]
    if not spec.empty:
        lines = [
            f"{b} ({_names(s[:2])})" for b, s in zip(spec["banner"], spec["strong"], strict=True)
        ]
        out.append(
            "Specialists, stocking an aisle far more fully than most: " + _list(lines[:6]) + "."
        )
    if not aisles.empty:
        a = aisles[aisles["banner"].isin(set(r["banner"]))].dropna(subset=["level"])
        spread = a.groupby("category")["level"].agg(
            lambda v: v.max() - v.min() if len(v) >= 4 else np.nan
        )
        spread = spread.dropna().sort_values(ascending=False)
        if not spread.empty:
            top = spread.head(2)
            out.append(
                "Prices differ most between banners in "
                + _list(
                    [
                        f"{CATEGORY_LABEL.get(k, k).lower()} ({v:.0f} points apart)"
                        for k, v in top.items()
                    ]
                )
                + "; least in "
                + f"{CATEGORY_LABEL.get(spread.index[-1], spread.index[-1]).lower()} ({spread.iloc[-1]:.0f} points)."
            )
    if not stores.empty:
        st_ = stores.dropna(subset=["level"])
        st_ = st_[st_["banner"].isin(set(r["banner"]))]
        iqr = (
            st_.groupby("banner")["level"]
            .agg(lambda v: float(v.quantile(0.9) - v.quantile(0.1)) if len(v) >= 8 else np.nan)
            .dropna()
            .sort_values(ascending=False)
        )
        if len(iqr) >= 2:
            out.append(
                f"Stores vary most within {iqr.index[0]} (the cheapest tenth and the dearest tenth "
                f"of its stores are {iqr.iloc[0]:.0f} points apart) and least within {iqr.index[-1]} "
                f"({iqr.iloc[-1]:.0f} points)."
            )
    return out


# ---------------------------------------------------------------------------
#  Loading from the job outputs (cached by file times)
# ---------------------------------------------------------------------------


@dataclass
class Assortment:
    inputs: Inputs
    matrix: pd.DataFrame
    aisles: pd.DataFrame
    banners: pd.DataFrame
    stores: pd.DataFrame
    reach: pd.DataFrame
    has_store_prices: bool

    @property
    def empty(self) -> bool:
        return self.matrix.empty


def build(inp: Inputs, *, has_store_prices: bool = True) -> Assortment:
    m = banner_item_matrix(inp)
    a = aisle_matrix(m, inp.items)
    b = banner_profiles(m, a, inp)
    s = store_profiles(inp, b, m)
    return Assortment(inp, m, a, b, s, item_reach(m, b), has_store_prices)


_cache: dict[str, tuple[tuple, Assortment]] = {}


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def load() -> Assortment:
    """From the catalogue and produce files on disk (empty until the jobs have run)."""
    import catalog as C
    import data as D
    import produce as P

    key = (
        _mtime(C.PRODUCTS_FILE),
        _mtime(C.STORE_PRICES_FILE),
        _mtime(C.BANNERS_FILE),
        _mtime(P.PRICES_FILE),
    )
    hit = _cache.get("a")
    if hit and hit[0] == key:
        return hit[1]
    store_prices = C._read(C.STORE_PRICES_FILE)
    summary = C._read(C.BANNERS_FILE)
    if not summary.empty:
        summary = summary.assign(banner=summary["banner"].replace(D.ALIASES))
    inp = assemble(
        products=C.products(),
        term_en=C.TERM_EN,
        store_prices=store_prices,
        banner_summary=summary,
        produce_std=P.main_basis(P.standard()),
        stores=D.stores_df(),
        chains=D.chains_df(),
    )
    out = build(inp, has_store_prices=not store_prices.empty)
    _cache["a"] = (key, out)
    return out


def report(a: Assortment) -> str:
    """Plain-text profiles and differences (for a terminal or a message)."""
    lines = [
        f"{a.inputs.items['item_id'].nunique()} items compared, "
        f"{int(a.banners['ranked'].sum())} banners with {MIN_PROFILE_STORES}+ stores, "
        f"{len(a.stores)} stores. Store prices for the catalogue: "
        f"{'yes' if a.has_store_prices else 'not built yet (produce only)'}.",
        "",
        "How the chains differ:",
        *[f"- {s}" for s in differences(a.banners, a.aisles, a.stores)],
        "",
        "Banner profiles:",
    ]
    for r in a.banners[a.banners["ranked"]].to_dict("records"):
        lv = "n/a" if not np.isfinite(r["level"]) else f"{r['level']:+.1f}%"
        lines.append(
            f"- {r['banner']} [{r['brand']}] {r['stores']} stores, level {lv}, "
            f"range {r['breadth'] * 100:.0f}%: {r['summary']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(report(load()))
