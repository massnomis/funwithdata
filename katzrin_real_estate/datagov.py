"""Fetch records from a data.gov.il dataset (CKAN datastore), with paging.

Usage from the command line:

    python datagov.py --resource-id <id> --query קצרין --out katzrin.csv

The resource ID is the dataset's resource id on data.gov.il (the "resource" page
shows it in the API section). It is not hard-coded here: it has to be checked
against the live site before use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests

CKAN_URL = "https://data.gov.il/api/3/action/datastore_search"
PAGE_SIZE = 500
TIMEOUT_S = 30


class DataGovError(RuntimeError):
    """The data.gov.il request failed, or the answer was not what was expected."""


def fetch_records(
    resource_id: str,
    query: str,
    *,
    max_records: int = 5_000,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Every record whose text matches ``query``, up to ``max_records``."""
    if not resource_id.strip():
        raise DataGovError("No resource ID given.")
    http = session or requests.Session()

    records: list[dict] = []
    offset = 0
    while len(records) < max_records:
        params = {
            "resource_id": resource_id.strip(),
            "q": query,
            "limit": min(PAGE_SIZE, max_records - len(records)),
            "offset": offset,
        }
        batch, total = _page(http, params)
        records.extend(batch)
        offset += len(batch)
        if not batch or offset >= total:
            break

    frame = pd.DataFrame(records)
    return frame.drop(columns=["_full_text"], errors="ignore")


def _page(http: requests.Session, params: dict) -> tuple[list[dict], int]:
    try:
        response = http.get(CKAN_URL, params=params, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        raise DataGovError(f"Could not reach data.gov.il: {exc}") from exc

    if response.status_code != 200:
        raise DataGovError(
            f"data.gov.il answered HTTP {response.status_code}. "
            "Check the resource ID: an unknown ID gives this error."
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise DataGovError("data.gov.il did not return JSON. Check the resource ID.") from exc
    if not body.get("success"):
        message = (body.get("error") or {}).get("message") or "unknown error"
        raise DataGovError(f"data.gov.il refused the query: {message}")

    result = body.get("result") or {}
    return list(result.get("records") or []), int(result.get("total") or 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save data.gov.il records to a CSV file.")
    parser.add_argument("--resource-id", required=True)
    parser.add_argument("--query", default="קצרין", help="text to search for (default: קצרין)")
    parser.add_argument("--max-records", type=int, default=5_000)
    parser.add_argument("--out", type=Path, default=Path("records.csv"))
    args = parser.parse_args(argv)

    try:
        frame = fetch_records(args.resource_id, args.query, max_records=args.max_records)
    except DataGovError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # utf-8-sig so Hebrew opens correctly in Excel
    frame.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"saved {len(frame)} records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
