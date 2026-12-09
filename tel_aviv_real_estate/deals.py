"""Real-estate deals for a city, from the Tax Authority's open data on odata.org.il.

The dataset is "nadlan" (https://www.odata.org.il/dataset/nadlan), licensed under
Creative Commons Attribution. Its records are read through the CKAN datastore API,
which the portal publishes for this purpose.

Each record has a street but no house number, so deals are placed on the map by
street (see geo.py and scripts/geocode_streets.py).
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import requests

API_URL = "https://www.odata.org.il/api/3/action/datastore_search"
RESOURCE_ID = "24eabceb-faea-4f92-9e94-df710c29cae7"  # "part 1.csv" of the nadlan dataset
CITY_NAME = "תל אביב -יפו"  # the spelling the dataset uses, with a space before the hyphen
USER_AGENT = "funwithdata-tel-aviv-real-estate/1.0 (open-data map)"
PAGE_SIZE = 5000
TIMEOUT_S = 120

COLUMNS = ["date", "price", "street", "kind", "area_m2", "floor", "building_year"]

# dealnaturedescription values (Hebrew, as published) for homes, and what they mean.
KIND_LABELS = {
    "דירה בבית קומות": "Apartment in a block",
    "דירה": "Apartment",
    "קוטג' דו משפחתי": "Two-family house",
    "קוטג' חד משפחתי": "Detached house",
    "משרד": "Office",
    "חנות": "Shop",
    "מחסנים": "Storage",
    "קרקע למגורים": "Residential land",
}
HOME_KINDS = frozenset({"Apartment in a block", "Apartment", "Two-family house", "Detached house"})
UNSTATED = "Not stated"


class DealsError(RuntimeError):
    """The open-data service did not return deal records."""


def fetch_city_deals(
    city: str = CITY_NAME,
    *,
    session: requests.Session | None = None,
    page_size: int = PAGE_SIZE,
) -> list[dict[str, Any]]:
    """Every deal record for one city, read page by page from the datastore."""
    http = session or requests.Session()
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        try:
            response = http.get(
                API_URL,
                params={
                    "resource_id": RESOURCE_ID,
                    "filters": _json({"city_name": city}),
                    # A stable sort is required: without one the pages overlap and
                    # some records are repeated and others missing.
                    "sort": "_id asc",
                    "limit": page_size,
                    "offset": offset,
                },
                headers={"User-Agent": USER_AGENT},
                timeout=TIMEOUT_S,
            )
        except requests.RequestException as exc:
            raise DealsError(f"Could not reach odata.org.il: {exc}") from exc
        if response.status_code != 200:
            raise DealsError(f"odata.org.il answered HTTP {response.status_code}.")
        try:
            body = response.json()
        except ValueError as exc:
            raise DealsError("odata.org.il did not return JSON.") from exc
        if not body.get("success"):
            raise DealsError("odata.org.il reported an error for the deal query.")
        page = body["result"]["records"]
        records += page
        offset += len(page)
        if not page or offset >= body["result"]["total"]:
            return records


def _json(value: dict[str, str]) -> str:
    return json.dumps(value, ensure_ascii=False)


def _kind(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        return UNSTATED
    name = value.strip()
    return KIND_LABELS.get(name, name)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return None if pd.isna(number) else number


def parse_deals(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Tidy records into one row per deal, with the columns in COLUMNS.

    Rows with no street, no date or no usable price are dropped. ``area_m2`` comes
    from the ``dealnature`` field, which the dataset uses for the floor area.
    """
    if not records:
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.DataFrame(records)

    price = frame["dealamount"].map(_number)
    date = pd.to_datetime(frame["dealdatetime"], errors="coerce")
    street = frame["street"].astype("string").str.strip()
    kind = frame["dealnaturedescription"].map(_kind)
    deals = pd.DataFrame(
        {
            "date": date,
            "price": price,
            "street": street,
            "kind": kind,
            "area_m2": frame["dealnature"].map(_number),
            "floor": frame["floorno"].astype("string").str.strip(),
            "building_year": frame["buildingyear"].map(_number).astype("Int64"),
        }
    )
    deals = deals.dropna(subset=["date", "price", "street"])
    deals = deals[(deals["street"] != "") & (deals["price"] > 0)]
    deals["price"] = deals["price"].astype("int64")
    return deals.sort_values("date", ascending=False).reset_index(drop=True)
