"""Area (town) views of a basket: the cheapest compared store in each area, and the stores in one area."""

from __future__ import annotations

import pandas as pd


def usable_areas(stores: pd.DataFrame) -> pd.DataFrame:
    """Compared stores that have an area. Stores with no mapped area are left out."""
    if stores.empty or "area_id" not in stores.columns:
        return stores.iloc[0:0]
    area = stores["area_id"]
    return stores[area.notna() & (area.astype(str) != "")]


def area_summary(stores: pd.DataFrame) -> pd.DataFrame:
    """One row per area: its number of compared stores and its cheapest store's estimated total."""
    usable = usable_areas(stores)
    if usable.empty:
        return usable
    counts = usable.groupby("area_id").size().rename("stores")
    best = usable.sort_values(["est_total", "carried"], ascending=[True, False]).drop_duplicates(
        "area_id"
    )
    cols = [
        c
        for c in ("area_id", "city_en", "city", "banner", "store_name", "est_total", "carried")
        if c in best
    ]
    out = best[cols].merge(counts, left_on="area_id", right_index=True)
    return out.sort_values("est_total").reset_index(drop=True)


def area_stores(stores: pd.DataFrame, area_id: str, limit: int = 200) -> pd.DataFrame:
    """The compared stores in one area, cheapest first."""
    usable = usable_areas(stores)
    if usable.empty:
        return usable
    picked = usable[usable["area_id"] == area_id]
    return picked.sort_values(["est_total", "carried"], ascending=[True, False]).head(limit)


def hood_summary(stores: pd.DataFrame, area_id: str | None, names: dict[int, dict]) -> pd.DataFrame:
    """One row per neighbourhood that has compared stores (of one area, or of the whole country when
    area_id is None): its name, its number of stores and its cheapest store's estimated total.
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
    best = usable.sort_values(["est_total", "carried"], ascending=[True, False]).drop_duplicates(
        "hood"
    )
    cols = [
        c
        for c in ("hood", "area_id", "banner", "store_name", "city_en", "est_total", "carried")
        if c in best
    ]
    out = best[cols].merge(counts, left_on="hood", right_index=True)
    out["hood"] = out["hood"].astype(int)
    out["hood_name"] = out["hood"].map(lambda h: names.get(int(h), {}).get("name", ""))
    return out.sort_values("est_total").reset_index(drop=True)


def hood_stores(stores: pd.DataFrame, area_id: str, hood: int, limit: int = 200) -> pd.DataFrame:
    """The compared stores of one neighbourhood, cheapest first."""
    if stores.empty or "hood" not in stores.columns:
        return stores.iloc[0:0]
    usable = usable_areas(stores)
    picked = usable[(usable["area_id"] == area_id) & (usable["hood"] == hood)]
    return picked.sort_values(["est_total", "carried"], ascending=[True, False]).head(limit)
