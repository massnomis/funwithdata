"""Store filters shared by the store directory and the store maps."""

from __future__ import annotations

import pandas as pd

from ..bridge import config
from . import hoods, places


def live_stores(all_stores: pd.DataFrame) -> pd.DataFrame:
    return all_stores[all_stores["is_live"]]


def filter_stores(
    df: pd.DataFrame, town: str | None = None, brand: str | None = None, q: str | None = None
) -> pd.DataFrame:
    if town:
        df = df[df["city"] == town]
    if brand:
        df = df[df["brand"] == brand]
    if q and q.strip():
        hay = (
            df["store_name"].fillna("")
            + " "
            + df["address"].fillna("")
            + " "
            + df["banner"].fillna("")
            + " "
            + df["city_en"].fillna("")
        )
        df = df[hay.str.contains(q.strip(), case=False, regex=False)]
    return df


def in_place(
    df: pd.DataFrame, stores: pd.DataFrame, area: str | None, hood: int | None
) -> pd.DataFrame:
    """The rows in the chosen town or neighbourhood; all of them when none is chosen."""
    if not area and hood is None:
        return df
    hood_of = hoods.store_hoods() if hood is not None and getattr(config, "CACHE_DIR", "") else {}
    return places.filter_by_place(df, stores, area, hood, hood_of)
