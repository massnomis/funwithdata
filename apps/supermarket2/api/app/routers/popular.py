"""Popular items (most widely stocked) and neighbourhood shopping costs."""

from __future__ import annotations

import statistics
from collections import defaultdict

from fastapi import APIRouter, Query

from .. import bridge
from ..logic import hoods as H
from ..logic.popular import popular_rows
from .products import _catalogue_as_of, _catalogue_rows, banner_label, city_label, store_label

router = APIRouter(prefix="/api", tags=["popular"])

NOTE = (
    "Popular means stocked by the most stores among the collected "
    "catalogue of everyday items. We have no sales figures, so this is "
    "not a best-sellers list."
)


@router.get("/popular")
def popular(limit: int = Query(100, ge=1, le=200), category: str | None = None) -> dict:
    rows = popular_rows(_catalogue_rows(), limit=limit, category=category)
    for r in rows:
        r["cheapest_banner"] = banner_label(r.get("cheapest_banner"))
        r["cheapest_store"] = store_label(r.get("cheapest_store"))
        r["cheapest_city"] = city_label(r.get("cheapest_city"))
    cats = sorted({str(r.get("category")) for r in _catalogue_rows() if r.get("category")})
    return {
        "count": len(rows), "items": rows, "categories": cats,
        "prices_as_of": _catalogue_as_of(), "note": NOTE,
    }


@router.get("/neighbourhoods")
def neighbourhoods(items: int = Query(20, ge=5, le=50)) -> dict:
    """What the top-`items` popular basket costs by neighbourhood.

    Per store: its own prices for items it carries, national typical for the
    rest (same estimate rule as the basket page), only stores carrying at
    least half the items. Per hood: median and cheapest of those stores.
    Stores with no mapped neighbourhood are left out and counted."""
    top = popular_rows(_catalogue_rows(), limit=items)
    typical = {r["barcode"]: r["typical"] for r in top if r["typical"]}
    try:
        matrix = bridge.catalog.store_prices()
    except Exception:
        matrix = None
    if matrix is None or getattr(matrix, "empty", True) or not typical:
        return {"ready": False, "items": top, "hoods": [],
                "note": "Neighbourhood costs are not collected yet."}
    wanted = {int(b) for b in typical}
    sub = matrix[matrix["barcode"].astype("int64").isin(wanted)]
    per_store: dict[str, dict[int, float]] = defaultdict(dict)
    for bc, sid, price in zip(sub["barcode"], sub["store_id"], sub["price"], strict=False):
        if price and float(price) > 0:
            per_store[str(sid)][int(bc)] = float(price)
    hood_of = H.store_hoods()
    names = H.hood_names()
    typical_total = sum(typical.values())
    by_hood: dict[int, list[dict]] = defaultdict(list)
    unmapped = 0
    for sid, prices in per_store.items():
        carried = len(prices)
        if carried < max(1, len(typical) // 2):
            continue
        est = sum(prices.get(int(b), t) for b, t in typical.items())
        hood = hood_of.get(sid)
        if hood is None:
            unmapped += 1
            continue
        by_hood[int(hood)].append({"store_id": sid, "est_total": round(est, 2),
                                   "carried": carried})
    rows = []
    for hood, stores in by_hood.items():
        totals = sorted(s["est_total"] for s in stores)
        meta = names.get(hood, {})
        rows.append({
            "hood": hood, "hood_name": meta.get("name", ""),
            "settlement": meta.get("settlement", ""),
            "stores": len(stores),
            "median_total": round(statistics.median(totals), 2),
            "cheapest_total": totals[0],
            "vs_typical_pct": round((statistics.median(totals) / typical_total - 1) * 100, 1)
            if typical_total else None,
        })
    rows.sort(key=lambda r: r["median_total"])
    return {
        "ready": bool(rows), "items": top, "item_count": len(typical),
        "typical_total": round(typical_total, 2),
        "hoods": rows, "hood_count": len(rows),
        "stores_unmapped": unmapped,
        "prices_as_of": _catalogue_as_of(),
        "note": (
            "Median estimated cost of the same popular basket in each "
            "neighbourhood. Missing items are estimated at the national "
            "typical price; only stores carrying at least half the basket "
            "count. Neighbourhoods with one store are that store's price."
        ),
    }
