"""Bargains and current deals."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Query

from ..bridge import catalog as C
from ..bridge import config
from ..bridge import data as D
from ..errors import upstream
from ..frames import records
from ..logic import hoods, places
from ..logic.deals import bargains

router = APIRouter(prefix="/api", tags=["deals"])


SORTS = {
    "price": True,
    "save": False,
    "off": False,
    "updated": False,
}  # column: cheapest or smallest first


def _load(min_off: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with upstream():
        return bargains(min_off), C.banner_deals(min_off), C.promo_deals()


def _with_coords(df: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    # No deals, or no stores table yet (the stores frame is empty when there were no deals): nothing to place.
    if df.empty or stores.empty:
        return df.reindex(columns=[*df.columns, "lat", "lon", "dot_lat", "dot_lon"])
    coords = (
        stores[["store_id", "lat", "lon", "dot_lat", "dot_lon"]]
        .drop_duplicates("store_id")
        .astype({"dot_lat": "float64", "dot_lon": "float64"})
    )
    # The geocoded street address, where there is one, beats the feed's town-level dot.
    positions = hoods.store_positions() if getattr(config, "CACHE_DIR", "") else {}
    for i, sid in zip(coords.index, coords["store_id"], strict=False):
        if sid in positions:
            coords.loc[i, ["dot_lat", "dot_lon"]] = positions[sid]
    return df.merge(coords, on="store_id", how="left")


def _narrow(
    df: pd.DataFrame, q: str | None, max_age_days: int | None, sort: str | None
) -> pd.DataFrame:
    """Text search, age limit and order. With none of them the list is left as it was."""
    if df.empty:
        return df
    if q and q.strip():
        hay = pd.Series("", index=df.index)
        for col in ("name", "name_en", "banner", "store_name", "city_en", "city"):
            if col in df.columns:
                hay = hay + " " + df[col].fillna("").astype(str)
        hay = hay.str.lower()
        for word in q.lower().split():
            keep = hay.str.contains(word, regex=False)
            df, hay = df[keep], hay[keep]
    if max_age_days is not None:
        updated = pd.to_datetime(df["updated"], utc=True, errors="coerce")
        df = df[updated >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=max_age_days)]
    if sort:
        key = (
            (lambda s: pd.to_datetime(s, utc=True, errors="coerce")) if sort == "updated" else None
        )
        df = df.sort_values(sort, ascending=SORTS[sort], kind="stable", na_position="last", key=key)
    return df


@router.get("/deals")
def deals(
    min_off: float = Query(10.0, ge=5, le=90),
    kind: str = Query("all", pattern="^(all|product|produce)$"),
    category: str | None = None,
    limit: int = Query(300, ge=1, le=2000),
    offset: int = Query(0, ge=0, le=1_000_000),
    q: str | None = Query(None, max_length=80),
    sort: str | None = Query(None, pattern="^(off|price|save|updated)$"),
    max_age_days: int | None = Query(None, ge=1, le=3650),
    area: str | None = Query(None, max_length=40),
    hood: int | None = Query(None, ge=0),
) -> dict:
    df, banners, promos = _load(min_off)
    stores = D.stores_df() if not df.empty else pd.DataFrame()
    if area or hood is not None:
        hood_of = hoods.store_hoods() if hood is not None else {}
        df = places.filter_by_place(df, stores, area, hood, hood_of)
    if kind != "all":
        df = df[df["kind"] == kind]
    if category:
        df = df[df["category"] == category]
    df = _narrow(df, q, max_age_days, sort)
    page = _with_coords(df.iloc[offset : offset + limit], stores)
    return {
        "count": int(len(df)),
        "offset": offset,
        "min_off": min_off,
        "deals": records(
            page,
            [
                "barcode",
                "name",
                "name_en",
                "category",
                "price",
                "typical",
                "off",
                "save",
                "banner",
                "store_name",
                "city_en",
                "city",
                "unit",
                "kind",
                "updated",
                "store_id",
                "dot_lat",
                "dot_lon",
                "lat",
                "lon",
            ],
        ),
        "banner_deals": records(banners.head(200)),
        "promos": records(promos.head(200)),
    }
