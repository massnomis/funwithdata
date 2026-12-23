"""Staples index: how each banner's prices for the 16 staples compare with the national typical."""

from __future__ import annotations

from fastapi import APIRouter, Query

from ..bridge import data as D
from ..errors import upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["index"])


@router.get("/index")
def staples_index(min_stores: int = Query(1, ge=1, le=50)) -> dict:
    with upstream():
        prices = D.staples_prices(block=True)
    pi = D.price_index(prices)
    frame = pi.index
    frame = frame[frame["stores"] >= min_stores].sort_values("index", ignore_index=True)
    return {
        "count": int(len(frame)),
        "rows": records(frame, ["banner", "brand", "items", "stores", "index", "vs_typical"]),
    }
