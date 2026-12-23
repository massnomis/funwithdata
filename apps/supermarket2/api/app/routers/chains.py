"""Chains (brands) and their banners, towns, stores and freshness."""

from __future__ import annotations

import logging

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from ..bridge import config
from ..bridge import data as D
from ..errors import bi, soft, upstream
from ..frames import clean, records
from ..logic.stores import filter_stores, in_place, live_stores

router = APIRouter(prefix="/api", tags=["chains"])
log = logging.getLogger(__name__)

# The web app renders warnings in both languages; keep the cause in the server log, not in the response.
FEEDS_UNAVAILABLE = bi(
    "Feed freshness is unavailable right now.",
    "מידע על עדכניות הנתונים אינו זמין כרגע.",
)


def _cutoff() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=config.LIVE_FEED_DAYS)


@router.get("/brands")
def brands() -> dict:
    with upstream():
        df = D.brands_df()
    cutoff = _cutoff()
    df = df.assign(live=df["last_update"] >= cutoff)
    return {
        "count": len(df),
        "live_days": config.LIVE_FEED_DAYS,
        "brands": records(
            df, ["brand", "stores", "banners", "cities", "per_store", "last_update", "live"]
        ),
    }


@router.get("/brands/{brand}")
def brand(brand: str) -> dict:
    with upstream():
        all_brands = D.brands_df()
        chains = D.chains_df()
        stores = D.stores_df()
    row = all_brands[all_brands["brand"] == brand]
    if row.empty:
        raise HTTPException(status_code=404, detail=bi("No chain with that name.", "אין רשת בשם הזה."))
    info = row.iloc[0]
    banners = chains[(chains["brand"] == brand) & chains["is_real"]].sort_values(
        "stores", ascending=False
    )
    bstores = stores[(stores["brand"] == brand) & (stores["is_real"] == True)]  # noqa: E712

    feeds_err = None
    try:
        _, feeds = D.pipeline()
        fresh = feeds.set_index("chain_id")[["status", "hours", "promo_rows"]]
        banners = banners.join(fresh, on="chain_id")
    except Exception:  # pipeline status is optional on this page
        log.warning("feed freshness unavailable for brand %s", brand, exc_info=True)
        feeds_err = FEEDS_UNAVAILABLE

    towns = D.area_summary(bstores)
    staples_index: list[dict] = []
    staples_err = None
    pi_result, staples_err = soft(
        lambda: D.price_index(D.staples_prices(block=True)).index,
        "The staples index",
        "מדד מוצרי היסוד",
    )
    if pi_result is not None:
        staples_index = records(
            pi_result[pi_result["brand"] == brand],
            ["banner", "items", "stores", "index", "vs_typical"],
        )

    return {
        "brand": brand,
        "stores": int(info["stores"]),
        "banners_count": int(info["banners"]),
        "towns_count": int(info["cities"]),
        "per_store": round(float(info["per_store"]), 1),
        "last_update": clean(info["last_update"]),
        "live": bool(info["last_update"] >= _cutoff()),
        "banners": records(
            banners,
            [
                "banner",
                "sub_he",
                "stores",
                "listings",
                "per_store",
                "promo_rows",
                "observed_at",
                "status",
                "hours",
            ],
        ),
        "towns": records(towns, ["area", "stores", "places", "lat", "lon"]),
        "staples_index": staples_index,
        "warnings": [w for w in (feeds_err, staples_err) if w],
    }


@router.get("/stores")
def stores(
    town: str | None = None,
    brand: str | None = None,
    q: str | None = None,
    area: str | None = Query(None, max_length=40),
    hood: int | None = Query(None, ge=0),
) -> dict:
    with upstream():
        all_stores = D.stores_df()
    live = live_stores(all_stores)
    towns = (
        live.loc[live["city"] != ""]
        .groupby("city")
        .agg(count=("store_id", "count"), city_en=("city_en", "first"))
        .reset_index()
        .sort_values("count", ascending=False)
    )
    df = in_place(filter_stores(live, town, brand, q), all_stores, area, hood)
    return {
        "placed": bool(area or hood is not None),
        "count": int(len(df)),
        "towns_count": int(df.loc[df["city"] != "", "city"].nunique()),
        "chains_count": int(df["brand"].nunique()),
        "banners_count": int(df["banner"].nunique()),
        "town_options": records(towns, ["city", "city_en", "count"]),
        "by_banner": records(
            df.groupby("banner")
            .size()
            .sort_values(ascending=False)
            .head(14)
            .reset_index(name="stores"),
            ["banner", "stores"],
        ),
        "stores": records(
            df.sort_values(["city", "banner", "store_name"]).head(3000),
            [
                "store_id",
                "banner",
                "brand",
                "store_name",
                "address",
                "city",
                "city_en",
                "postal",
                "store_number",
                "lat",
                "lon",
                "last_seen",
                "location_how",
            ],
        ),
        "truncated": bool(len(df) > 3000),
    }
