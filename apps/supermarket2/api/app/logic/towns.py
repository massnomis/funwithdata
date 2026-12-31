"""Area (town) views of a basket: the cheapest compared store in each area, and the stores in one area.

Cheapest means cheapest among stores that carry most of the basket, the same
rule Supermarket Explorer uses: at least three quarters of the items, stepping
down to half (never below) when fewer than three stores in the group qualify.
A store listing 1 of 20 items is mostly estimated at typical prices, so it
must not headline as cheapest; it is left out of the ranked list entirely.
A group where no store reaches half still shows its best-carrying store, so a
town never vanishes from the map.

Stale stores (price file older than the caller's threshold, or undated) stay
listed and flagged, but rank below every fresh eligible store: a stale total
must never silently win cheapest. When every eligible store is stale the
cheapest stale store still headlines, flagged.
"""

from __future__ import annotations

import math

import pandas as pd


def usable_areas(stores: pd.DataFrame) -> pd.DataFrame:
    """Compared stores that have an area. Stores with no mapped area are left out."""
    if stores.empty or "area_id" not in stores.columns:
        return stores.iloc[0:0]
    area = stores["area_id"]
    return stores[area.notna() & (area.astype(str) != "")]


def _ranked(pool: pd.DataFrame) -> pd.DataFrame:
    """Fresh before stale, then cheapest, then listing more of the basket."""
    if "stale" in pool.columns:
        pool = pool.assign(_stale_tier=pool["stale"].fillna(True).astype(bool).astype(int))
        out = pool.sort_values(
            ["_stale_tier", "est_total", "carried"], ascending=[True, True, False]
        )
        return out.drop(columns="_stale_tier")
    return pool.sort_values(["est_total", "carried"], ascending=[True, False])


def _pool(group: pd.DataFrame, n_items: int | None) -> pd.DataFrame:
    """Stores in one group eligible to headline as cheapest, cheapest first."""
    if group.empty or not n_items or n_items <= 1 or "carried" not in group.columns:
        return _ranked(group)
    floor = max(1, math.ceil(n_items / 2))
    used = max(math.ceil(n_items * 0.75), floor)
    while True:
        pool = group[group["carried"] >= used]
        if len(pool) >= min(3, len(group)) or used <= floor:
            break
        used -= 1
    if pool.empty:  # nobody carries half: best-carrying stores only, town stays visible
        pool = group[group["carried"] == group["carried"].max()]
    return _ranked(pool)


def ranked_stores(stores: pd.DataFrame, n_items: int | None = None) -> pd.DataFrame:
    """Every compared store, eligible cheapest first (the headline order)."""
    return _pool(stores, n_items)


def _cheapest_per_group(usable: pd.DataFrame, key: str, n_items: int | None) -> pd.DataFrame:
    rows = [_pool(group, n_items).iloc[0] for _, group in usable.groupby(key, sort=False)]
    return pd.DataFrame(rows) if rows else usable.iloc[0:0]


def area_summary(stores: pd.DataFrame, n_items: int | None = None) -> pd.DataFrame:
    """One row per area: its number of compared stores and its cheapest eligible store."""
    usable = usable_areas(stores)
    if usable.empty:
        return usable
    counts = usable.groupby("area_id").size().rename("stores")
    best = _cheapest_per_group(usable, "area_id", n_items)
    cols = [
        c
        for c in ("area_id", "city_en", "city", "banner", "store_name", "address", "est_total", "carried", "prices_as_of", "stale")
        if c in best
    ]
    out = best[cols].merge(counts, left_on="area_id", right_index=True)
    return out.sort_values("est_total").reset_index(drop=True)


def area_stores(
    stores: pd.DataFrame, area_id: str, limit: int = 200, n_items: int | None = None
) -> pd.DataFrame:
    """The eligible compared stores in one area, cheapest first."""
    usable = usable_areas(stores)
    if usable.empty:
        return usable
    return _pool(usable[usable["area_id"] == area_id], n_items).head(limit)


def hood_summary(
    stores: pd.DataFrame, area_id: str | None, names: dict[int, dict], n_items: int | None = None
) -> pd.DataFrame:
    """One row per neighbourhood that has compared stores (of one area, or of the whole country when
    area_id is None): its name, its number of stores and its cheapest eligible store's total.
    Needs a `hood` column."""
    if stores.empty or "hood" not in stores.columns:
        return stores.iloc[0:0]
    usable = usable_areas(stores)
    usable = usable[usable["hood"].notna()]
    if area_id is not None:
        usable = usable[usable["area_id"] == area_id]
    if usable.empty:
        return usable
    counts = usable.groupby("hood").size().rename("stores")
    medians = usable.groupby("hood")["est_total"].median().rename("median_total")
    best = _cheapest_per_group(usable, "hood", n_items)
    cols = [
        c
        for c in ("hood", "area_id", "banner", "store_name", "city_en", "est_total", "carried", "prices_as_of", "stale")
        if c in best
    ]
    out = best[cols].merge(counts, left_on="hood", right_index=True)
    out = out.merge(medians, left_on="hood", right_index=True)
    out["hood"] = out["hood"].astype(int)
    out["hood_name"] = out["hood"].map(lambda h: names.get(int(h), {}).get("name", ""))
    return out.sort_values("est_total").reset_index(drop=True)


def hood_stores(
    stores: pd.DataFrame, area_id: str, hood: int, limit: int = 200, n_items: int | None = None
) -> pd.DataFrame:
    """The eligible compared stores of one neighbourhood, cheapest first."""
    if stores.empty or "hood" not in stores.columns:
        return stores.iloc[0:0]
    usable = usable_areas(stores)
    picked = usable[(usable["area_id"] == area_id) & (usable["hood"] == hood)]
    return _pool(picked, n_items).head(limit)
