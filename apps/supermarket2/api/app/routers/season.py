"""In season: produce priced per kilo, and each item's history, brands and varieties."""

from __future__ import annotations

import calendar
import time
from datetime import UTC, datetime

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from ..bridge import data as D
from ..bridge import produce as P
from ..errors import upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["season"])

SUMMARY_COLUMNS = [
    "key",
    "item",
    "he",
    "emoji",
    "kind",
    "basis",
    "typical",
    "cheapest_brand",
    "cheapest_brand_price",
    "dearest_brand",
    "dearest_brand_price",
    "min",
    "cheapest_store",
    "cheapest_store_banner",
    "cheapest_store_city",
    "stores",
    "chains",
    "net_move",
    "cuts_21d",
    "rises_21d",
    "in_season",
    "year_round",
    "months",
]
KINDS = {"fruit": "fruit", "veg": "veg", "both": None}


def produce_prices_as_of() -> str | None:
    """When the produce price file behind these pages was built, so shelf
    prices carry their real age (same pattern as the catalogue build time
    dating Popular). None when unknown: the page then says so out loud
    instead of reading as fresh. Exotic fruit shares this price file."""
    try:
        age_h = P.built_age()
    except Exception:
        return None
    if age_h is None:
        return None
    return datetime.fromtimestamp(time.time() - age_h * 3600, UTC).isoformat()


@router.get("/season")
def season(kind: str = Query("fruit", pattern="^(fruit|veg|both)$")) -> dict:
    with upstream():
        summ = P.summary()
        building = bool(P.is_building())
        month = calendar.month_name[D.now_il().month]
    if summ.empty:
        return {
            "ready": False,
            "building": building,
            "message": "Produce prices are still being built. Try again shortly.",
        }
    wanted = KINDS[kind]
    df = summ if wanted is None else summ[summ["kind"] == wanted]
    kg = df[df["basis"] == "kg"]
    cheapest = kg.sort_values("typical").iloc[0] if not kg.empty else None
    falling = df[df["net_move"] <= -30]
    drops = df.dropna(subset=["net_move"]).sort_values(
        ["net_move", "cuts_21d"], ascending=[True, False]
    )
    biggest = drops.iloc[0] if not drops.empty and drops.iloc[0]["net_move"] < 0 else None
    months = [calendar.month_abbr[m] for m in range(1, 13)]
    return {
        "ready": True,
        "prices_as_of": produce_prices_as_of(),
        "month": month,
        "kind": kind,
        "cheapest_kg": records(
            pd.DataFrame([cheapest]), ["key", "item", "emoji", "typical", "cheapest_brand"]
        )[0]
        if cheapest is not None
        else None,
        "biggest_drop": records(
            pd.DataFrame([biggest]), ["key", "item", "emoji", "net_move", "cuts_21d"]
        )[0]
        if biggest is not None
        else None,
        "falling_count": int(len(falling)),
        "items": [
            {**row, "months": [months[m - 1] for m in (row.get("months") or []) if 1 <= m <= 12]}
            for row in records(df.sort_values("typical"), SUMMARY_COLUMNS)
        ],
    }


@router.get("/season/{key}")
def season_item(key: str) -> dict:
    with upstream():
        summ = P.summary()
        hist = P.history()
        brands = P.brand_matrix()
        varieties = P.varieties(key)
        std = P.main_basis(P.standard())
    row = summ[summ["key"] == key]
    if row.empty:
        raise HTTPException(status_code=404, detail="No such produce item.")
    h = hist[hist["key"] == key].sort_values("date")
    b = brands[brands["key"] == key].sort_values("price")
    return {
        "prices_as_of": produce_prices_as_of(),
        "item": records(row, SUMMARY_COLUMNS)[0],
        "history": records(h, ["date", "typical", "cheapest_chain", "stores"]),
        "brands": records(b, ["brand", "price", "stores", "typical", "vs_typical"]),
        "varieties": records(
            varieties, ["name", "brand", "basis", "organic", "price", "low", "stores"]
        ),
        "map": records(
            std[std["key"] == key].drop_duplicates("store_id"),
            [
                "store_id",
                "banner",
                "store_name",
                "city_en",
                "price",
                "dot_lat",
                "dot_lon",
                "lat",
                "lon",
            ],
        )
        if not std.empty
        else [],
    }
