"""Pipeline health: freshness of each chain feed and processing timelines."""

from __future__ import annotations

from fastapi import APIRouter

from ..bridge import config
from ..bridge import data as D
from ..errors import soft, upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["pipeline"])


@router.get("/pipeline")
def pipeline() -> dict:
    with upstream():
        raw, feeds = D.pipeline()
    cut_h = config.LIVE_FEED_DAYS * 24
    stale = feeds[feeds["hours"].isna() | (feeds["hours"] > cut_h)].sort_values(
        "hours", ascending=False, na_position="first"
    )
    counts = feeds["status"].value_counts().to_dict()
    files, files_err = soft(
        lambda: D.files_timeline(48, 60), "The file timeline", "ציר הזמן של הקבצים"
    )
    rows, rows_err = soft(
        lambda: D.rows_timeline(48, 60), "The row timeline", "ציר הזמן של השורות"
    )
    return {
        "status": (raw.get("status") or "unknown").lower(),
        "last_processed": raw.get("lastOverallUpdate"),
        "newest_file": feeds["last_update"].max().isoformat() if len(feeds) else None,
        "total_chains": int(raw.get("totalChains", len(feeds))),
        "counts": {k: int(v) for k, v in counts.items()},
        "live_days": config.LIVE_FEED_DAYS,
        "totals": {
            "price_rows": int(feeds["price_rows"].sum()),
            "listings_now": int(feeds["listings_now"].sum()),
            "promo_rows": int(feeds["promo_rows"].sum()),
            "stores": int(feeds["stores"].sum()),
        },
        "feeds": records(
            feeds.sort_values("hours", na_position="last"),
            [
                "banner",
                "status",
                "hours",
                "last_update",
                "stores",
                "listings_now",
                "price_rows",
                "promo_rows",
            ],
        ),
        "stale": records(
            stale, ["banner", "hours", "last_update", "stores", "listings_now", "is_real"]
        ),
        "files_per_hour": records(files, ["site", "start", "files"]) if files is not None else [],
        "rows_per_hour": records(rows, ["site", "start", "loaded", "published"])
        if rows is not None
        else [],
        "timeline_errors": [e for e in (files_err, rows_err) if e],
    }
