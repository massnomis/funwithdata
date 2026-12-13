"""Exotic fruit: the tropical and unusual fruit in the produce data, with more market detail.

Everything here works on frames the produce and wholesale modules already build, so
the page needs no new collection run:

* shelf prices per chain and store come from ``produce.prices()`` / ``produce.standard()``
  (the chains' own price files, refreshed every 6 hours);
* wholesale prices come from the Ministry of Agriculture's survey at each market
  (``wholesale.latest(site)`` and ``wholesale.daily(site)``): Tzrifin daily, Jerusalem weekly;
* history comes from ``produce.history()`` (one snapshot a day) and the stored Tzrifin days.

A fruit that neither source has (dragon fruit is often missing from the chains' files) still
gets a row, with ``priced`` False, so the page can say so instead of leaving it out.

No Streamlit here: these are plain functions over frames, tested in tests/test_exotic.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from categories import PRODUCE_BY_KEY

# Tropical and exotic fruit in the produce catalogue (categories.PRODUCE), roughly by how
# often Israeli shops carry them. Avocado and bananas are left out: they are everyday fruit.
EXOTIC_KEYS: tuple[str, ...] = (
    "dragonfruit",
    "mango",
    "pineapple",
    "kiwi",
    "passion",
    "papaya",
    "guava",
    "lychee",
    "anona",
    "carambola",
    "prickly_pear",
    "longan",
    "feijoa",
    "jackfruit",
    "durian",
)
# Always the first featured fruit, priced or not.
FEATURED_FIRST = "dragonfruit"
FEATURED_COUNT = 4
# A shelf price for market-to-shelf needs at least this many stores (wholesale.py uses 40
# for everyday produce; exotic fruit is sold in far fewer shops).
MIN_SHELF_STORES = 5
MARKETS: dict[int, str] = {1: "Tzrifin", 2: "Jerusalem"}
# Sold so differently at the market and in shops that a markup would mislead.
NOT_COMPARABLE: dict[str, str] = {
    "pineapple": "the market prices whole fruit of unknown size, by the kilo or per fruit",
}


def is_exotic(key: str) -> bool:
    return key in EXOTIC_KEYS


# ---------------------------------------------------------------------------
#  The line-up: one row per fruit, priced or not
# ---------------------------------------------------------------------------


def lineup(summ: pd.DataFrame) -> pd.DataFrame:
    """One row per exotic fruit in EXOTIC_KEYS order. Priced fruit carry the produce
    summary's columns (typical, cheapest chain and store, 30-day move…); the rest have
    ``priced`` False and empty prices."""
    base = pd.DataFrame(
        [
            {
                "key": k,
                "item": PRODUCE_BY_KEY[k].en,
                "he": PRODUCE_BY_KEY[k].he,
                "emoji": PRODUCE_BY_KEY[k].emoji,
                "label": PRODUCE_BY_KEY[k].label,
                "months": PRODUCE_BY_KEY[k].months,
                "order": i,
            }
            for i, k in enumerate(EXOTIC_KEYS)
        ]
    )
    if summ is None or summ.empty:
        out = base.assign(priced=False)
    else:
        extra = summ[summ["key"].isin(EXOTIC_KEYS)].drop(
            columns=[c for c in ("item", "he", "emoji", "label", "months") if c in summ.columns]
        )
        out = base.merge(extra, on="key", how="left")
        out["priced"] = out["typical"].notna() if "typical" in out else False
    for col in ("typical", "stores", "chains"):
        if col not in out:
            out[col] = np.nan
    return out.sort_values("order", ignore_index=True)


def featured(line: pd.DataFrame, n: int = FEATURED_COUNT) -> list[str]:
    """Dragon fruit first, whether priced or not, then the most widely sold of the rest."""
    rest = line[(line["key"] != FEATURED_FIRST) & line["priced"]].sort_values(
        ["stores", "order"], ascending=[False, True]
    )
    picks = [FEATURED_FIRST] + rest["key"].tolist()
    if len(picks) < n:  # too few priced: fill up in catalogue order
        picks += [k for k in EXOTIC_KEYS if k not in picks]
    return picks[:n]


def kilo_tile(line: pd.DataFrame) -> tuple[str, str, str | None]:
    """The page's per-kilo tile: the fruit with the lowest typical price per kilo, and what
    its cheapest store charges. The typical price is the median store's, so the tile says so
    and gives the cheapest store beside it, instead of calling the median "cheapest"."""
    label = "Lowest typical per kilo"
    if line is None or line.empty or "priced" not in line:
        return label, "—", None
    kg = line[line["priced"] & line["basis"].eq("kg")] if "basis" in line else line.iloc[0:0]
    kg = kg.dropna(subset=["typical"]).sort_values(["typical", "order"])
    if kg.empty:
        return label, "—", None
    r = kg.iloc[0]
    note = f"{r['item']}: the typical store's price."
    low = r.get("min")
    if pd.notna(low) and float(low) < float(r["typical"]):
        where = ", ".join(
            str(r[c])
            for c in ("cheapest_store_banner", "cheapest_store", "cheapest_store_city")
            if c in r and pd.notna(r[c]) and str(r[c]).strip()
        )
        note += f" The cheapest store sells it for {money_cell(low)}" + (
            f" ({where})." if where else "."
        )
    return label, money_cell(r["typical"]), note


# ---------------------------------------------------------------------------
#  Shelf prices: per chain, per store, and who carries what
# ---------------------------------------------------------------------------


def chain_prices(std: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per chain (brand) for one fruit, from each chain's everyday variety on the
    fruit's main basis: stores, cheapest, typical and dearest store price, and the
    cheapest store. Cheapest chain first."""
    g = std[std["key"] == key] if not std.empty else std
    if g.empty:
        return pd.DataFrame(
            columns=["brand", "stores", "min", "median", "max", "store", "banner", "city", "vs"]
        )
    cheapest = g.sort_values("price").drop_duplicates("brand").set_index("brand")
    out = (
        g.groupby("brand")
        .agg(
            stores=("store_id", "nunique"),
            min=("price", "min"),
            median=("price", "median"),
            max=("price", "max"),
        )
        .reset_index()
    )
    out["store"] = out["brand"].map(cheapest["store_name"])
    out["banner"] = out["brand"].map(cheapest["banner"]) if "banner" in g else out["brand"]
    out["city"] = out["brand"].map(cheapest["city"])
    out["vs"] = (out["median"] / float(g["price"].median()) - 1) * 100
    return out.sort_values(["median", "brand"], ignore_index=True)


def store_prices(std: pd.DataFrame, key: str, town: str | None = None) -> pd.DataFrame:
    """Every store's price for one fruit, cheapest first (optionally in one town)."""
    g = std[std["key"] == key] if not std.empty else std
    if town and not g.empty:
        g = g[g["city"] == town]
    return g.sort_values(["price", "store_name"], ignore_index=True)


def carriers(prices: pd.DataFrame, keys: tuple[str, ...] = EXOTIC_KEYS) -> pd.DataFrame:
    """Which chains carry which fruit: per fruit and chain, the stores selling any fresh
    version of it, out of the chain's stores in the produce data (``share``, %). The
    denominator is stores the produce run priced anything at, so a chain whose files we
    don't read doesn't count as not carrying a fruit."""
    if prices.empty:
        return pd.DataFrame(columns=["key", "brand", "stores", "chain_stores", "share"])
    per_chain = prices.groupby("brand")["store_id"].nunique().rename("chain_stores")
    d = prices[prices["key"].isin(keys)]
    out = (d.groupby(["key", "brand"])["store_id"].nunique().rename("stores").reset_index()).merge(
        per_chain, on="brand"
    )
    out["share"] = out["stores"] / out["chain_stores"] * 100
    return out.sort_values(["key", "share"], ascending=[True, False], ignore_index=True)


def chain_profile(carry: pd.DataFrame, total: int = len(EXOTIC_KEYS)) -> pd.DataFrame:
    """Per chain: how many of the exotic fruits it sells anywhere, and at what share of its
    stores on average. Widest range first."""
    if carry.empty:
        return pd.DataFrame(columns=["brand", "fruits", "of", "avg_share"])
    out = (
        carry.groupby("brand")
        .agg(fruits=("key", "nunique"), avg_share=("share", "mean"))
        .reset_index()
        .assign(of=total)
    )
    return out.sort_values(["fruits", "avg_share"], ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
#  Wholesale: each market, and the markup to the shelf
# ---------------------------------------------------------------------------


def market_prices(
    latest_by_site: dict[int, pd.DataFrame], keys: tuple[str, ...] = EXOTIC_KEYS
) -> pd.DataFrame:
    """Per market, fruit and basis: the latest wholesale price (median over the surveyed
    varieties), its range, the survey date, and how it compares with the variety's own
    year average. ``latest_by_site`` maps a market id to ``wholesale.latest(site)``."""
    rows = []
    for site, lat in latest_by_site.items():
        if lat is None or lat.empty:
            continue
        d = lat[lat["key"].isin(keys) & lat["price"].notna()]
        for (key, unit), g in d.groupby(["key", "basis"]):
            year = g["year"].median()
            price = float(g["price"].median())
            rows.append(
                {
                    "site": int(site),
                    "market": MARKETS.get(int(site), str(site)),
                    "key": key,
                    "basis": unit,
                    "wholesale": price,
                    "low": float(g["price"].min()),
                    "high": float(g["price"].max()),
                    "varieties": int(len(g)),
                    "names": " · ".join(g["name"].astype(str)),
                    "date": g["date"].max(),
                    "year_avg": float(year) if pd.notna(year) else np.nan,
                    "vs_year": (price / year - 1) * 100 if pd.notna(year) and year else np.nan,
                }
            )
    cols = [
        "site",
        "market",
        "key",
        "basis",
        "wholesale",
        "low",
        "high",
        "varieties",
        "names",
        "date",
        "year_avg",
        "vs_year",
    ]
    return pd.DataFrame(rows, columns=cols)


def market_price_for(
    market: pd.DataFrame, key: str, basis: str, site: int = 1
) -> tuple[float, str] | None:
    """The market's latest price for a fruit, in the shops' unit when the market has one.
    Returns (price, basis) or None when the market doesn't survey the fruit. When the
    market only prices it in another unit, that unit comes back so it can be labelled."""
    if market.empty:
        return None
    m = market[(market["key"] == key) & (market["site"] == site)]
    if m.empty:
        return None
    same = m[m["basis"] == basis]
    row = (same if not same.empty else m).iloc[0]
    return float(row["wholesale"]), str(row["basis"])


def money_cell(value: object, decimals: int = 2) -> str:
    """₪ text for a table cell, with a dash for a missing value."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"₪{v:,.{decimals}f}" if np.isfinite(v) else "—"


def pct_cell(value: object) -> str:
    """Signed whole-number percent for a table cell, with a dash for a missing value."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{'+' if v > 0 else ('−' if v < 0 else '')}{abs(v):.0f}%"


def market_cell(market: pd.DataFrame, key: str, basis: str, site: int = 1) -> str:
    """Table text for the market price: plain ₪ when it's in the shops' unit, ₪…/kg or
    ₪…/unit when the market prices it another way, and a dash when it isn't surveyed."""
    hit = market_price_for(market, key, basis, site)
    if hit is None:
        return "—"
    price, unit = hit
    text = money_cell(price)
    if unit != basis and text != "—":
        text += "/unit" if unit == "unit" else "/kg"
    return text


def shelf_floor(
    prices: pd.DataFrame, keys: tuple[str, ...] = EXOTIC_KEYS, min_stores: int = MIN_SHELF_STORES
) -> pd.DataFrame:
    """Per fruit and basis, the shelf price to set against the market's: across stores,
    the median of each store's cheapest fresh, non-organic version (as wholesale.py does
    for everyday produce), where at least ``min_stores`` stores sell it."""
    cols = ["key", "basis", "shelf", "stores"]
    if prices.empty:
        return pd.DataFrame(columns=cols)
    d = prices[prices["key"].isin(keys)]
    if "organic" in d:
        d = d[~d["organic"].astype(bool)]
    per_store = d.groupby(["key", "basis", "store_id"])["price"].min().reset_index()
    out = (
        per_store.groupby(["key", "basis"])
        .agg(shelf=("price", "median"), stores=("store_id", "nunique"))
        .reset_index()
    )
    return out[out["stores"] >= min_stores].reset_index(drop=True)[cols]


def markups(market: pd.DataFrame, shelf: pd.DataFrame) -> pd.DataFrame:
    """Market against shelf, per market and fruit, on the same basis only (per kilo against
    per kilo). ``markup`` is the shelf price over the wholesale one, in %. It stays empty,
    with a ``note``, where the two don't compare: a fruit in NOT_COMPARABLE, or a shelf
    price under the market's (the units differ, not a bargain)."""
    if market.empty or shelf.empty:
        return pd.DataFrame(
            columns=[*market.columns, "shelf", "stores", "gap", "markup", "share", "note"]
        )
    m = market.merge(shelf, on=["key", "basis"])
    m["gap"] = m["shelf"] - m["wholesale"]
    m["markup"] = (m["shelf"] / m["wholesale"] - 1) * 100
    m["share"] = m["wholesale"] / m["shelf"] * 100
    m["note"] = ""
    odd = m["key"].isin(list(NOT_COMPARABLE))
    m.loc[odd, "note"] = m.loc[odd, "key"].map(NOT_COMPARABLE)
    under = ~odd & (m["shelf"] < m["wholesale"])
    m.loc[under, "note"] = "the shelf price is under the market's, so the units differ"
    bad = odd | under
    m.loc[bad, ["gap", "markup", "share"]] = np.nan
    return m.sort_values(["site", "markup"], ascending=[True, False], ignore_index=True)


# ---------------------------------------------------------------------------
#  Trends and seasons
# ---------------------------------------------------------------------------


def shelf_trend(hist: pd.DataFrame, key: str, unit: str) -> pd.DataFrame:
    """The daily snapshots (``produce.history()``) for one fruit: date, typical store
    price, the cheapest chain's typical price."""
    cols = ["date", "typical", "cheapest_chain"]
    if hist is None or hist.empty:
        return pd.DataFrame(columns=cols)
    h = hist[(hist["key"] == key) & (hist["basis"] == unit)]
    return h[cols].sort_values("date", ignore_index=True)


def market_trend(series: pd.DataFrame, key: str, unit: str) -> pd.DataFrame:
    """One fruit's wholesale price per market day: the median over its surveyed varieties
    sold on ``unit`` (``series`` is ``wholesale.series(wholesale.daily(site))``)."""
    cols = ["date", "wholesale"]
    if series is None or series.empty or "name" not in series:
        return pd.DataFrame(columns=cols)
    import wholesale as W  # noqa: PLC0415 (wholesale reads its cache on demand)

    names = series["name"].drop_duplicates()
    ok = {n for n in names if W.item_key(n) == key and W.basis(n) == unit}
    s = series[series["name"].isin(ok)]
    if s.empty:
        return pd.DataFrame(columns=cols)
    return (
        s.groupby("date")["price"]
        .median()
        .rename("wholesale")
        .reset_index()
        .sort_values("date", ignore_index=True)
    )


def market_months(trend: pd.DataFrame, min_days: int = 3) -> pd.DataFrame:
    """The market's price by calendar month over the stored days: month (1-12), the median
    price, market days, and ``vs`` (% against the median over all months). A month needs
    ``min_days`` market days to count. Low months are when the fruit is plentiful."""
    cols = ["month", "price", "days", "vs"]
    if trend is None or trend.empty:
        return pd.DataFrame(columns=cols)
    t = trend.assign(month=pd.to_datetime(trend["date"]).dt.month)
    out = (
        t.groupby("month")
        .agg(price=("wholesale", "median"), days=("wholesale", "size"))
        .reset_index()
    )
    out = out[out["days"] >= min_days]
    if out.empty:
        return pd.DataFrame(columns=cols)
    out["vs"] = (out["price"] / float(out["price"].median()) - 1) * 100
    return out.reset_index(drop=True)[cols]


def cheapest_months(months: pd.DataFrame, n: int = 3) -> list[int]:
    """The n months with the lowest market price, in calendar order."""
    if months.empty:
        return []
    return sorted(months.nsmallest(n, "price")["month"].astype(int).tolist())


__all__ = [
    "EXOTIC_KEYS",
    "FEATURED_FIRST",
    "MARKETS",
    "NOT_COMPARABLE",
    "is_exotic",
    "lineup",
    "featured",
    "chain_prices",
    "store_prices",
    "carriers",
    "chain_profile",
    "market_prices",
    "shelf_floor",
    "markups",
    "shelf_trend",
    "market_trend",
    "market_months",
    "cheapest_months",
    "kilo_tile",
]
