"""Price history: over.org.il's shelf timelines, and the staples' longer-run series."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from .. import bridge
from ..bridge import config
from ..logic.popular import popular_rows
from .products import _catalogue_rows
from ..bridge import data as D
from ..frames import records
from ..logic import over as O

router = APIRouter(prefix="/api", tags=["history"])


def _over(call):
    try:
        return call()
    except O.OverError as err:
        raise HTTPException(
            status_code=502,
            detail=f"over.org.il did not answer just now ({err}). Try again in a minute.",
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


@router.get("/history/popular")
def popular_history_items(limit: int = Query(100, ge=1, le=100)) -> dict:
    """The top-100 most widely stocked items, for the history picker.
    Per-item series: /history/shelf/{barcode} (over.org.il states) and
    /history/staples/{barcode} (reconstructed monthly typical)."""
    return {"items": popular_rows(_catalogue_rows(), limit=limit)}


@router.get("/history/staples/{barcode}")
def staple_history(barcode: str) -> dict:
    valid = {str(bc) for bc, _, _ in config.STAPLES}
    top = {r["barcode"] for r in popular_rows(_catalogue_rows(), limit=100)}
    if barcode not in valid and barcode not in top:
        raise HTTPException(status_code=404, detail="Not a staple or top-100 popular item.")
    with_error = None
    try:
        pp = D.product_prices(int(barcode))
        long = D.long_price_history(pp.stores, start=pd.Timestamp("2020-01-01"))
    except Exception as err:  # the page shows the reason and keeps the rest
        raise HTTPException(
            status_code=502, detail=f"Prices are unavailable right now ({err})."
        ) from err
    own = []
    try:
        snap = bridge.catalog.history(int(barcode))
        if snap is not None and not snap.empty:
            own = records(snap, [c for c in ("date", "typical", "min", "max", "stores")
                                 if c in snap.columns])
    except Exception:
        own = []
    return {
        "barcode": barcode,
        "points": records(long),
        "stores_now": int(len(pp.stores)),
        "error": with_error,
        "own_snapshots": own,
        "method": (
            "Monthly points are reconstructed from current stores' last "
            "price-change dates, not observed history; months need 100+ "
            "stores. Own daily snapshots (own_snapshots) are observed and "
            "build from Dec 2026. For the full per-chain record use the "
            "shelf history (over.org.il)."
        ),
    }
