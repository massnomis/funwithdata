"""Exotic fruit: prices per kilo, the market and shelf markup, who carries what."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..bridge import exotic as E
from ..bridge import produce as P
from ..bridge import wholesale as W
from ..errors import upstream
from ..frames import records
from .season import produce_prices_as_of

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
        # The markup table sets two clocks against each other: shelf prices
        # from the produce price file, wholesale prices from the Tzrifin
        # survey (site 1 is the market whose markups are shown below).
        # Date both, or the page reads as one undated "now".
        survey_day = W.survey_date(1)
    priced = line[line["priced"]] if "priced" in line else line
    good = marks.dropna(subset=["markup"]) if not marks.empty and "markup" in marks else marks
    if not good.empty and "site" in good:
        good = good[good["site"] == 1]
    return {
        "ready": True,
        "prices_as_of": produce_prices_as_of(),
        "wholesale_as_of": survey_day.date().isoformat() if survey_day is not None else None,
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
        raise HTTPException(status_code=404, detail="Not an exotic fruit on this page.")
    with upstream():
        P.prices()
        std = P.main_basis(P.standard())
        std = std[std["key"] == key] if not std.empty else std
        chains = E.chain_prices(std, key)
        stores = E.store_prices(std, key)
    return {
        "key": key,
        "prices_as_of": produce_prices_as_of(),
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
