"""The static data files that nadlan.gov.il publishes for its own town and neighbourhood pages.

The site (the Israel Tax Authority's real-estate site) loads plain JSON files from
``https://data.nadlan.gov.il/api``: for each settlement and neighbourhood, the average price
(or rent) by number of rooms every quarter, a price change, a rental yield, and the place's
coordinates. Nothing here is behind a login or a bot check.

What is *not* here: the individual deals (price, area, floor), which the site serves only
behind its bot check, and so are left alone. That is why this project has no price per square
metre, balcony or land price.

No Streamlit in this module, so it can be tested alone.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import requests

log = logging.getLogger(__name__)

BASE_URL = "https://data.nadlan.gov.il/api"
USER_AGENT = "funwithdata-nadlan/1.0 (+https://nadlan.ziondata.link)"
# robots.txt on www.nadlan.gov.il asks crawlers for a 5 second delay between requests.
CRAWL_DELAY_S = 5.0
TIMEOUT_S = 40
ROOMS = ("3", "4", "5", "all")
MARKETS = ("buy", "rent")


class SourceError(Exception):
    """A request failed in a way that may pass: network error, or a server error status."""


def parse_json(raw: bytes) -> Any:
    """JSON as the site writes it: a byte-order mark up front, and bare ``NaN`` for gaps."""
    return json.loads(raw.decode("utf-8-sig"), parse_constant=lambda _name: None)


class Client:
    """Polite reader of the data files: one request at a time, with a pause between them."""

    def __init__(
        self,
        delay_s: float = CRAWL_DELAY_S,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.delay_s = delay_s
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def get(self, path: str) -> Any | None:
        """The JSON document at ``path``, or ``None`` if the site has no such file.

        The file store answers 403 or 404 for a file that does not exist. Raises
        ``SourceError`` on network errors and other statuses, which may pass.
        """
        if self._last is not None:
            wait = self.delay_s - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        try:
            response = self._session.get(f"{BASE_URL}/{path}", timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            raise SourceError(f"{path}: {exc}") from exc
        finally:
            self._last = self._clock()
        if response.status_code in (403, 404):
            return None
        if response.status_code != 200:
            raise SourceError(f"{path}: HTTP {response.status_code}")
        try:
            return parse_json(response.content)
        except ValueError as exc:
            raise SourceError(f"{path}: not JSON ({exc})") from exc


def page_path(kind: str, market: str, place_id: int) -> str:
    return f"pages/{kind}/{market}/{place_id}.json"


def settlement_ids(poly_index: dict) -> list[int]:
    """Settlement codes from ``index/PolyNeighSett.json``.

    That file maps each map polygon to ``[street id, neighbourhood id, settlement code]``.
    """
    codes = {v[2] for v in poly_index.values() if isinstance(v, list) and len(v) > 2 and v[2]}
    return sorted(int(c) for c in codes)


_transformer = None


def itm_to_wgs84(x: float | None, y: float | None) -> tuple[float, float] | None:
    """Israeli Transverse Mercator (EPSG:2039) metres to ``(latitude, longitude)``."""
    if x is None or y is None:
        return None
    global _transformer
    if _transformer is None:
        from pyproj import Transformer

        _transformer = Transformer.from_crs(2039, 4326, always_xy=True)
    lon, lat = _transformer.transform(x, y)
    return lat, lon


def to_float(value: Any) -> float | None:
    """A number, or ``None``: the files mix numbers, numeric strings and gaps."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN


def parse_page(kind: str, market: str, doc: dict) -> dict:
    """The facts in one page file, in the shape the store keeps.

    ``series`` are quarterly ``(rooms, year, month, price, country_price)`` rows, where price
    is the place's own average and country_price is the national average. ``summary`` is the
    last-year average and its change per room count. ``neighborhoods`` lists the settlement's
    neighbourhoods; ``neighborhood_prices`` (rent pages only) their latest rent.
    """
    if kind == "settlement":
        place_id, name = doc.get("settlementID"), doc.get("settlementName")
        settlement_id, own = place_id, "settlementPrice"
    else:
        place_id, name = doc.get("neighborhoodId"), doc.get("neighborhoodName")
        settlement_id, own = doc.get("settlementID"), "neighborhoodPrice"
    if place_id is None:
        raise ValueError(f"no place id in {kind} {market} page")

    located = itm_to_wgs84(to_float(doc.get("x")), to_float(doc.get("y")))
    trends = doc.get("trends") or {}
    series, summary = [], []
    for block in trends.get("rooms") or []:
        rooms = str(block.get("numRooms"))
        for point in block.get("graphData") or []:
            series.append(
                (
                    rooms,
                    int(point["year"]),
                    int(point["month"]),
                    to_float(point.get(own)),
                    to_float(point.get("countryPrice")),
                )
            )
        stats = block.get("summary") or {}
        summary.append(
            (
                rooms,
                to_float(stats.get("lastYearAvgPrice")),
                to_float(stats.get("priceDifferencePercentage")),
            )
        )
    if not series or all(row[3] is None for row in series):
        # A renamed trends block otherwise parses as an empty place, replaces
        # the good page, and stays "fresh" for the whole refresh window.
        raise ValueError(f"{kind} {market} page {place_id} carried no price series")
    indexes = trends.get("indexes") or {}
    return {
        "id": int(place_id),
        "name": name or "",
        "settlement_id": int(settlement_id) if settlement_id is not None else None,
        "settlement_name": doc.get("settlementName") or "",
        "lat": located[0] if located else None,
        "lon": located[1] if located else None,
        "version": doc.get("version") or "",
        "series": series,
        "summary": summary,
        "indexes": {
            "price_increase": to_float(indexes.get("priceIncreases")),
            "yield": to_float(indexes.get("yield")),
            "luxury": to_float(indexes.get("luxury")),
        },
        "neighborhoods": [
            (int(n["id"]), n.get("title") or "")
            for n in doc.get("otherNeighborhoods") or []
            if n.get("id") is not None
        ],
        "neighborhood_prices": [
            (int(n["id"]), n.get("title") or "", to_float(n.get("price")))
            for n in doc.get("neighborhoodsPrices") or []
            if n.get("id") is not None
        ],
    }
