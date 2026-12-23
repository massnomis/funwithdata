"""Discounted-housing lotteries (Mechir LaMishtaken programme) from data.gov.il.

Source: Ministry of Construction and Housing, "נתונים תקופתיים - תכנית דירה בהנחה", on data.gov.il,
read through the official CKAN datastore API. Licence as published on data.gov.il.

What it is: subsidised new-build homes sold by lottery, with the published price per square metre.
What it is not: resale market prices. Keep the two apart in every figure shown.
No Streamlit here.
"""

from __future__ import annotations

import pandas as pd
import requests
from urban import normalize

RESOURCE_ID = "7c8255d0-49ef-49db-8904-4cf917586031"
DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
USER_AGENT = "funwithdata-nadlan/1.0 (+https://nadlan.ziondata.link)"
TIMEOUT_S = 60


def fetch(limit: int = 5000) -> pd.DataFrame:
    """All lottery records, with the price per m2 as a number. Raises on network errors."""
    r = requests.get(
        DATASTORE,
        params={"resource_id": RESOURCE_ID, "limit": limit},
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT_S,
    )
    r.raise_for_status()
    doc = r.json()
    if not doc.get("success"):
        raise RuntimeError("data.gov.il returned success=false")
    return parse(doc["result"]["records"])


def parse(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["price_m2"] = pd.to_numeric(
        df["PriceForMeter"].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )
    df["units"] = pd.to_numeric(df["LotteryHousingUnits"], errors="coerce")
    df["subscribers"] = pd.to_numeric(df["Subscribers"], errors="coerce")
    df["winners"] = pd.to_numeric(df["Winners"], errors="coerce")
    df["town"] = df["LamasName"].fillna("").str.strip()
    df["key"] = df["town"].map(normalize)
    df["date"] = pd.to_datetime(df["LotteryExecutionDate"], errors="coerce")
    df["demand"] = df["subscribers"] / df["units"]
    return df


def by_town(df: pd.DataFrame) -> pd.DataFrame:
    """One row per town: lotteries, units, the median price per m2, and demand (subscribers per unit).

    Price is the median over lotteries, and units, subscribers and lottery counts are per lottery, since
    one lottery can appear on several rows.
    """
    priced = df.dropna(subset=["price_m2"])
    lots = priced.drop_duplicates("LotteryId")
    price = (
        lots.groupby(["key", "town"])
        .agg(
            median_price_m2=("price_m2", "median"),
            min_price_m2=("price_m2", "min"),
            max_price_m2=("price_m2", "max"),
            latest=("date", "max"),
        )
        .reset_index()
    )
    counts = (
        lots.groupby(["key", "town"])
        .agg(
            lotteries=("LotteryId", "nunique"),
            projects=("ProjectId", "nunique"),
            units=("units", "sum"),
            subscribers=("subscribers", "sum"),
        )
        .reset_index()
    )
    g = price.merge(counts, on=["key", "town"])
    g["demand"] = g["subscribers"] / g["units"]
    return g.sort_values("median_price_m2", ascending=False)


def projects(df: pd.DataFrame, town: str) -> pd.DataFrame:
    sub = df[df["town"] == town].dropna(subset=["price_m2"])
    cols = [
        "ProjectName",
        "Neighborhood",
        "ProviderName",
        "price_m2",
        "units",
        "subscribers",
        "ProjectStatus",
        "date",
    ]
    return sub[cols].sort_values("date", ascending=False)
