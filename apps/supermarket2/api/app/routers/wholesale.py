"""Tzrifin wholesale market prices and how far the shelf sits above them."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from ..bridge import wholesale as W
from ..errors import bi, upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["wholesale"])

LATEST_COLUMNS = [
    "product_id",
    "name",
    "item",
    "variety",
    "key",
    "category",
    "basis",
    "grade",
    "price",
    "price_a",
    "price_m",
    "change",
    "week",
    "month",
    "year",
    "vs_month",
    "vs_year",
]


@router.get("/wholesale")
def wholesale(site: int = Query(1, ge=1, le=2)) -> dict:
    with upstream():
        lat = W.latest(site)
        day = W.survey_date(site)
        index = W.index(site)
        markup = W.markup(site)
    if lat.empty:
        return {
            "ready": False,
            "message": "The first wholesale survey is still downloading. Try again shortly.",
        }
    priced = lat.dropna(subset=["change"])
    movers_up = priced.sort_values("change", ascending=False).head(8)
    movers_down = priced.sort_values("change", ascending=True).head(8)
    return {
        "ready": True,
        "survey_date": day.date().isoformat() if day is not None else None,
        "items": int(len(lat)),
        "up": int((lat["change"] > 0.5).sum()),
        "down": int((lat["change"] < -0.5).sum()),
        "latest": records(lat.sort_values(["category", "name"]), LATEST_COLUMNS),
        "movers_up": records(movers_up, LATEST_COLUMNS),
        "movers_down": records(movers_down, LATEST_COLUMNS),
        "index": records(index, ["date", "index", "products"]),
        "markup": records(
            markup, ["key", "item", "kind", "basis", "wholesale", "shelf", "markup", "stores"]
        ),
    }


@router.get("/wholesale/{product_id}/history")
def wholesale_history(
    product_id: int, period: str = Query("monthly", pattern="^(monthly|yearly)$"), site: int = 1
) -> dict:
    with upstream():
        frame = (
            W.monthly_history(product_id, site)
            if period == "monthly"
            else W.yearly_history(product_id, site)
        )
    if frame is None or frame.empty:
        raise HTTPException(
            status_code=404,
            detail=bi("No history for this product.", "אין היסטוריה למוצר הזה."),
        )
    return {"product_id": product_id, "period": period, "points": records(frame)}
