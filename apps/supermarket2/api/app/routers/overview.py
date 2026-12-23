"""Front page numbers."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter

from ..bridge import config
from ..bridge import data as D
from ..errors import upstream

router = APIRouter(prefix="/api", tags=["overview"])


@router.get("/overview")
def overview() -> dict:
    with upstream():
        brands = D.brands_df()
        stores = D.stores_df()
        raw, feeds = D.pipeline()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=config.LIVE_FEED_DAYS)
    live_brands = brands[brands["last_update"] >= cutoff]
    live_stores = stores[stores["is_live"]]
    return {
        "chains": int(len(brands)),
        "live_chains": int(len(live_brands)),
        "stores": int(len(live_stores)),
        "towns": int(live_stores.loc[live_stores["city"] != "", "city"].nunique()),
        "pipeline_status": (raw.get("status") or "unknown").lower(),
        "stale_feeds": int(
            (feeds["hours"].isna() | (feeds["hours"] > config.LIVE_FEED_DAYS * 24)).sum()
        ),
        "live_days": config.LIVE_FEED_DAYS,
    }
