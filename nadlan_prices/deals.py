"""Resale deals from the local database: filters, medians per place, quarterly trends.

Medians, not means: one row can be a whole building. Price per m² uses the published
normalised figure (area x the share sold), which the source says is not exact for tiny shares.
The source's own caveats are in the About tab. No Streamlit here.
"""

from __future__ import annotations

import sqlite3
from datetime import date

import pandas as pd

from urban import normalize

APARTMENT_NATURES = {"דירה בבית קומות", "דירת גן", "דירה", "דירה בבניין", "דופלקס", "פנטהאוז", "מגורים"}


def load(conn: sqlite3.Connection, since: date) -> pd.DataFrame:
    df = pd.read_sql_query(
        "SELECT date, amount, nature, area_sqm, rooms, year_built, price_per_sqm_normalized AS ppm, "
        "settlement, settlement_code, gush, helka, addresses FROM deals WHERE date >= ?",
        conn, params=(since.isoformat(),),
    )
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["key"] = df["settlement"].fillna("").map(normalize)
    df["quarter"] = df["date"].dt.to_period("Q").dt.start_time
    return df.dropna(subset=["date"])


def apartments(df: pd.DataFrame) -> pd.DataFrame:
    """Dwellings only: flats, garden flats, and houses. Everything else is dropped."""
    return df[df["nature"].isin(APARTMENT_NATURES) | df["nature"].fillna("").str.contains("קוטג|דירה", regex=True)]


def by_place(df: pd.DataFrame) -> pd.DataFrame:
    """One row per settlement: deals, median amount, median price per m², median area and rooms."""
    g = df.groupby(["key", "settlement"]).agg(
        deals=("amount", "size"),
        median_amount=("amount", "median"),
        median_ppm=("ppm", "median"),
        median_area=("area_sqm", "median"),
        median_rooms=("rooms", "median"),
        latest=("date", "max"),
    ).reset_index()
    return g.sort_values("deals", ascending=False)


def quarterly(df: pd.DataFrame, settlement_key: str | None = None) -> pd.DataFrame:
    sub = df if settlement_key is None else df[df["key"] == settlement_key]
    return (sub.groupby("quarter")
            .agg(deals=("amount", "size"), median_ppm=("ppm", "median"), median_amount=("amount", "median"))
            .reset_index()
            .sort_values("quarter"))
