"""Front page numbers."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter

from ..bridge import config
from ..bridge import data as D
from ..cache import MISS, TTLCache
from ..errors import upstream
from ..frames import pipeline_status

router = APIRouter(prefix="/api", tags=["overview"])

# The front page asks for these numbers on every visit, and working them out
# reads the whole store and feed tables. The chains publish once a day, so
# ten minutes of reuse (the same span the basket answers use) cannot show a
# visitor anything meaningfully older, and the newest-file time in the
# answer says plainly how old the prices are.
CACHE = TTLCache(maxsize=1, ttl=600.0)


@router.get("/overview")
def overview() -> dict:
    cached = CACHE.get("overview")
    if cached is not MISS:
        return cached
    with upstream():
        brands = D.brands_df()
        stores = D.stores_df()
        raw, feeds = D.pipeline()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=config.LIVE_FEED_DAYS)
    live_brands = brands[brands["last_update"] >= cutoff]
    live_stores = stores[stores["is_live"]]
    answer = {
        "chains": int(len(brands)),
        "live_chains": int(len(live_brands)),
        "stores": int(len(live_stores)),
        "towns": int(live_stores.loc[live_stores["city"] != "", "city"].nunique()),
        "pipeline_status": pipeline_status(raw, feeds),
        "stale_feeds": int(
            (feeds["hours"].isna() | (feeds["hours"] > config.LIVE_FEED_DAYS * 24)).sum()
        ),
        "live_days": config.LIVE_FEED_DAYS,
        "newest_file": feeds["last_update"].max().isoformat() if len(feeds) else None,
    }
    CACHE.set("overview", answer)
    return answer
