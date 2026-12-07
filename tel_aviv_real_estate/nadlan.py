"""Client for the real-estate deals endpoint of nadlan.gov.il (Israel Tax Authority).

The endpoint takes a neighbourhood ID and returns the deals recorded for it.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

API_URL = "https://www.nadlan.gov.il/Nadlan.REST/Main/GetAssestAndDeals"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; funwithdata)",
    "Accept": "application/json",
    "Content-Type": "application/json",
    "Referer": "https://www.nadlan.gov.il/",
    "X-Requested-With": "XMLHttpRequest",
}
TIMEOUT_S = 20
ATTEMPTS = 3
COLUMNS = ["street", "price", "date"]


class NadlanError(RuntimeError):
    """nadlan.gov.il did not return deal data.

    ``transient`` is True for failures worth retrying (network errors, HTTP 5xx).
    """

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def fetch_deals(
    neighborhood_id: str,
    *,
    session: requests.Session | None = None,
    attempts: int = ATTEMPTS,
    pause_s: float = 2.0,
) -> list[dict[str, Any]]:
    """The raw deal records for one neighbourhood ID."""
    neighborhood_id = str(neighborhood_id).strip()
    if not neighborhood_id:
        raise NadlanError("No neighbourhood ID given.")

    http = session or requests.Session()
    params = {
        "ObjectID": neighborhood_id,
        "CurrentLavel": 3,
        "ObjectKey": "UNIQ_ID",
        "ObjectIDType": "text",
        "PageNo": 1,
    }
    for attempt in range(1, attempts + 1):
        try:
            return _post(http, params)
        except NadlanError as exc:
            if not exc.transient or attempt == attempts:
                raise
            time.sleep(pause_s * attempt)
    raise AssertionError("unreachable")  # the loop always returns or raises


def _post(http: requests.Session, params: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        # Redirects are not followed: the site redirects refused requests to a
        # static page, and following that would hide the real problem.
        response = http.post(
            API_URL, json=params, headers=HEADERS, timeout=TIMEOUT_S, allow_redirects=False
        )
    except requests.RequestException as exc:
        raise NadlanError(f"Could not reach nadlan.gov.il: {exc}", transient=True) from exc

    status = response.status_code
    if status >= 500:
        raise NadlanError(f"nadlan.gov.il answered HTTP {status}.", transient=True)
    if status != 200:
        raise NadlanError(
            f"nadlan.gov.il answered HTTP {status} instead of data. "
            "The request may have been refused."
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise NadlanError("nadlan.gov.il did not return JSON.") from exc
    records = body.get("AllResults") if isinstance(body, dict) else None
    if not isinstance(records, list):
        raise NadlanError("The answer from nadlan.gov.il had no deal list.")
    return records


def parse_deals(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Tidy deal records into ``street``, ``price`` (whole shekels) and ``date``.

    Rows without a street or a usable price are dropped.
    """
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)

    street = _column(frame, "STREET").astype("string").str.strip()
    price = pd.to_numeric(
        _column(frame, "DEALAMOUNT").astype("string").str.replace(",", "", regex=False),
        errors="coerce",
    )
    date = pd.to_datetime(_column(frame, "DEALDATETIME"), errors="coerce")

    deals = pd.DataFrame({"street": street, "price": price, "date": date})
    deals = deals.dropna(subset=["street", "price"])
    deals = deals[deals["street"] != ""]
    deals["price"] = deals["price"].astype("int64")
    return deals.sort_values("date", ascending=False).reset_index(drop=True)


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series([None] * len(frame), index=frame.index, dtype="object")
