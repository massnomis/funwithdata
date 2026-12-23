"""Exotic fruit: prices per kilo, the market and shelf markup, who carries what."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..bridge import exotic as E
from ..bridge import produce as P
from ..bridge import wholesale as W
from ..errors import bi, upstream
from ..frames import records

router = APIRouter(prefix="/api", tags=["exotic"])


@router.get("/exotic")
def exotic() -> dict:
    with upstream():
        summ = P.summary()
        if summ.empty:
            return {
                "ready": False,
                "message": "Fruit prices are still being collected. Check back soon.",
            }
        line = E.lineup(summ)
        prices = P.prices()
        market = E.market_prices({site: W.latest(site) for site in E.MARKETS})
        shelf = E.shelf_floor(prices)
        marks = E.markups(market, shelf)
        carriers = E.carriers(prices)
        profile = E.chain_profile(carriers)
    priced = line[line["priced"]] if "priced" in line else line
    good = marks.dropna(subset=["markup"]) if not marks.empty and "markup" in marks else marks
    if not good.empty and "site" in good:
        good = good[good["site"] == 1]
    return {
        "ready": True,
        "fruits_priced": int(len(priced)),
        "fruits_total": int(len(line)),
        "not_priced": records(line[~line["priced"]], ["item"]) if "priced" in line else [],
        "stores_selling": int(prices[prices["key"].isin(E.EXOTIC_KEYS)]["store_id"].nunique())
        if not prices.empty
        else 0,
        "lineup": records(
            line,
            [
                "key",
                "item",
                "he",
                "emoji",
                "label",
                "months",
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
                "priced",
            ],
        ),
        "markups": records(
            good, ["key", "market", "basis", "wholesale", "shelf", "markup", "stores"]
        ),
        "chains": records(profile, ["brand", "fruits", "avg_share", "of"]),
    }


@router.get("/exotic/{key}")
def exotic_item(key: str) -> dict:
    if key not in E.EXOTIC_KEYS:
        raise HTTPException(
            status_code=404,
            detail=bi("Not an exotic fruit on this page.", "פרי אקזוטי זה אינו בעמוד הזה."),
        )
    with upstream():
        P.prices()
        std = P.main_basis(P.standard())
        std = std[std["key"] == key] if not std.empty else std
        chains = E.chain_prices(std, key)
        stores = E.store_prices(std, key)
    return {
        "key": key,
        "chains": records(
            chains, ["brand", "stores", "min", "median", "max", "store", "banner", "city", "vs"]
        ),
        "stores": records(
            stores.head(300), ["store_id", "banner", "store_name", "city_en", "price"]
        )
        if stores is not None
        else [],
        "map": records(
            std.drop_duplicates("store_id"),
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
