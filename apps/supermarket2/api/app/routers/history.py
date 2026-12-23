"""Price history: over.org.il's shelf timelines, and the staples' longer-run series."""

from __future__ import annotations

import logging

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from ..bridge import config
from ..bridge import data as D
from ..errors import bi
from ..frames import records
from ..logic import over as O

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["history"])


def _over(call):
    try:
        return call()
    except O.OverError as err:
        log.warning("over.org.il failed", exc_info=err)
        raise HTTPException(
            status_code=502,
            detail=bi(
                "over.org.il did not answer just now. Try again in a minute.",
                "over.org.il לא ענה כרגע. נסו שוב בעוד דקה.",
            ),
        ) from err


@router.get("/history/shelf/search")
def shelf_search(q: str = Query(min_length=2, max_length=80)) -> dict:
    items = _over(lambda: O.search(q))
    return {"query": q, "items": items}


@router.get("/history/shelf/{item_code}")
def shelf_history(item_code: str) -> dict:
    hist = _over(lambda: O.history(item_code))
    promos = _over(lambda: O.promotions(item_code))
    states = [
        {**s, "chain_name": D.chain_en(s.get("chain_name"), s.get("chain"))}
        for s in hist.get("states") or []
    ]
    current = O.current_by_chain(states)
    today = pd.Timestamp.now(tz="Asia/Jerusalem").strftime("%Y-%m-%d")
    steps = O.timeline_steps(hist.get("timeline") or [], today)
    start = steps["date"].min() if not steps.empty else None
    return {
        "item_code": item_code,
        "truncated": bool(hist.get("truncated")),
        "current": records(current),
        "steps": records(steps),
        "record_start": None
        if start is None or pd.isna(start)
        else pd.Timestamp(start).date().isoformat(),
        "promotions": records(promos.head(50)),
    }


@router.get("/history/staples")
def staples() -> dict:
    return {
        "items": [
            {"barcode": str(bc), "label": label, "emoji": emoji}
            for bc, label, emoji in config.STAPLES
        ]
    }


@router.get("/history/staples/{barcode}")
def staple_history(barcode: str) -> dict:
    valid = {str(bc) for bc, _, _ in config.STAPLES}
    if barcode not in valid:
        raise HTTPException(
            status_code=404,
            detail=bi("Not one of the staples.", "פריט זה אינו אחד ממוצרי היסוד."),
        )
    with_error = None
    try:
        pp = D.product_prices(int(barcode))
        long = D.long_price_history(pp.stores, start=pd.Timestamp("2020-01-01"))
    except Exception as err:  # the page shows the message and keeps the rest
        log.exception("long price history failed for %s", barcode)
        raise HTTPException(
            status_code=502,
            detail=bi("Prices are unavailable right now.", "המחירים אינם זמינים כרגע."),
        ) from err
    return {
        "barcode": barcode,
        "points": records(long),
        "stores_now": int(len(pp.stores)),
        "error": with_error,
    }
