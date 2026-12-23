"""Resale deals from the local database: filters, medians per place, quarterly trends.

Medians, not means: one row can be a whole building. Only full ownership is kept
(portion missing or within 1% of 1). A fractional share is a different sale and is
dropped before any median or count. Price per m² uses the published normalised figure.
No Streamlit here.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date

import pandas as pd
import present as pr
from urban import normalize

APARTMENT_NATURES = {
    "דירה בבית קומות",
    "דירת גן",
    "דירה",
    "דירה בבניין",
    "דופלקס",
    "פנטהאוז",
    "מגורים",
}


def full_share(portion: pd.Series) -> pd.Series:
    """True for a whole unit. Missing portion is kept; anything clearly below or above 1 is not."""
    value = pd.to_numeric(portion, errors="coerce")
    return value.isna() | value.between(0.99, 1.01)


def since_months(newest: date, months: int) -> date:
    """The first day of a trailing window of ``months`` calendar months, ending on ``newest``."""
    return (pd.Timestamp(newest) - pd.DateOffset(months=int(months))).date()


RAW_NOTE = (
    "Sales after 17 September 2026 come from the Tax Authority's raw map layer (GovMap), not the "
    "processed feed, and each one is counted as a whole flat."
)


def sales_table(conn: sqlite3.Connection) -> str:
    """The table or view to read sales from: processed and raw-layer sales together when the raw
    layer is loaded (the ``sales`` view), otherwise the processed ``deals`` table alone."""
    found = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'view' AND name = 'sales'"
    ).fetchone()
    return "sales" if found else "deals"


def raw_rows(conn: sqlite3.Connection) -> int:
    """How many sales come from the raw layer (0 when it is not loaded)."""
    try:
        return conn.execute("SELECT COUNT(*) FROM govmap_deals").fetchone()[0]
    except sqlite3.OperationalError:
        return 0


def load(conn: sqlite3.Connection, since: date, until: date | None = None) -> pd.DataFrame:
    sql = (
        "SELECT date, amount, nature, area_sqm, rooms, year_built, portion_fraction, "
        "price_per_sqm_normalized AS ppm, settlement, settlement_code, gush, helka, sub_parcel, addresses "
        f"FROM {sales_table(conn)} WHERE date >= ?"
    )
    params = [since.isoformat()]
    if until is not None:
        sql += " AND date < ?"
        params.append(until.isoformat())
    df = pd.read_sql_query(sql, conn, params=params)
    if df.empty:
        return df
    df = df[full_share(df["portion_fraction"])].drop(columns=["portion_fraction"])
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["key"] = df["settlement"].fillna("").map(normalize)
    df["quarter"] = df["date"].dt.to_period("Q").dt.start_time
    return df.dropna(subset=["date"])


def apartments(df: pd.DataFrame) -> pd.DataFrame:
    """Dwellings only: flats, garden flats, and houses. Everything else is dropped."""
    return df[
        df["nature"].isin(APARTMENT_NATURES)
        | df["nature"].fillna("").str.contains("קוטג|דירה", regex=True)
    ]


def by_place(df: pd.DataFrame) -> pd.DataFrame:
    """One row per settlement: deals, median amount, median price per m², median area and rooms."""
    g = (
        df.groupby(["key", "settlement"])
        .agg(
            deals=("amount", "size"),
            median_amount=("amount", "median"),
            median_ppm=("ppm", "median"),
            median_area=("area_sqm", "median"),
            median_rooms=("rooms", "median"),
            latest=("date", "max"),
        )
        .reset_index()
    )
    return g.sort_values("deals", ascending=False)


def quarterly(df: pd.DataFrame, settlement_key: str | None = None) -> pd.DataFrame:
    sub = df if settlement_key is None else df[df["key"] == settlement_key]
    return (
        sub.groupby("quarter")
        .agg(
            deals=("amount", "size"),
            median_ppm=("ppm", "median"),
            median_amount=("amount", "median"),
        )
        .reset_index()
        .sort_values("quarter")
    )


# Fewest resale deals in the last 12 months for a place to appear in a ranking. Small places have
# noisy averages (a handful of sales can set the "average"). Per size the bar is lower.
CSV_COLUMNS = {  # deals-table column -> CSV header
    "date": "deal_date",
    "settlement": "place_hebrew",
    "settlement_code": "settlement_code",
    "addresses": "address",
    "nature": "property_type",
    "amount": "price_ils",
    "area_sqm": "area_m2",
    "ppm": "price_per_m2_ils",
    "rooms": "rooms",
    "year_built": "year_built",
    "gush": "gush",
    "helka": "helka",
    "sub_parcel": "sub_parcel",
}


def to_csv(df: pd.DataFrame) -> bytes:
    """Individual deals as a CSV that opens correctly in Excel (UTF-8 with a byte-order mark)."""
    out = df[[c for c in CSV_COLUMNS if c in df.columns]].rename(columns=CSV_COLUMNS)
    if "place_hebrew" in out:
        place = out.columns.get_loc("place_hebrew")
        out.insert(place + 1, "place_english", [pr.english(s) for s in out["place_hebrew"]])
    if "deal_date" in out:
        out = out.assign(deal_date=pd.to_datetime(out["deal_date"]).dt.strftime("%Y-%m-%d"))
    return out.to_csv(index=False).encode("utf-8-sig")


def address_parts(addresses: object) -> list[str]:
    """The addresses the register lists for a parcel, one per building entrance, in order."""
    if addresses is None or pd.isna(addresses):
        return []
    seen: dict[str, None] = {}
    for part in str(addresses).split(";"):
        part = " ".join(part.split())
        if part:
            seen.setdefault(part)
    return list(seen)


def street_of(address: str) -> str:
    """Street name without the house number ('חרמון 26' -> 'חרמון')."""
    return re.sub(r"\s*\d+\s*[א-תA-Za-z]?\s*$", "", address).strip()


def streets(df: pd.DataFrame) -> list[str]:
    """Distinct street names in a deals frame, sorted."""
    found = {street_of(a) for v in df["addresses"].dropna().unique() for a in address_parts(v)}
    return sorted(s for s in found if s)


def search_address(df: pd.DataFrame, text: str = "", street: str = "") -> pd.DataFrame:
    """Deals whose register address contains ``text`` (any case, spaces ignored) and, if given, a
    building on ``street``. Both empty returns everything."""
    out = df
    text = " ".join((text or "").split()).casefold()
    if text:
        hay = out["addresses"].fillna("").str.casefold().str.replace(r"\s+", " ", regex=True)
        out = out[hay.str.contains(text, regex=False)]
    if street:
        out = out[[street in {street_of(a) for a in address_parts(v)} for v in out["addresses"]]]
    return out


def with_buildings(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ``parcel`` (gush-helka) and ``buildings`` (how many addresses the register lists for the
    parcel). The register gives the addresses per parcel, not per sale, so with more than one
    building the sale cannot be tied to one of them."""
    out = df.copy()
    out["parcel"] = [
        f"{g}-{h}" if pd.notna(g) and pd.notna(h) else ""
        for g, h in zip(out["gush"], out["helka"], strict=True)
    ]
    out["buildings"] = [len(address_parts(v)) for v in out["addresses"]]
    return out


MIN_DEALS = {"all": 30, "3": 10, "4": 10, "5": 10}


def counts_last_year(conn: sqlite3.Connection) -> tuple[dict[tuple[str, str], int], str | None]:
    """Apartment deals in the 12 months up to the newest deal, per (normalised town, size), and that date.

    Size is "all", or "3"/"4"/"5" for the deal's room count rounded to a whole number.
    """
    try:
        newest = conn.execute(f"SELECT MAX(date) FROM {sales_table(conn)}").fetchone()[0]
    except sqlite3.OperationalError:
        return {}, None
    if not newest:
        return {}, None
    d = apartments(load(conn, since_months(date.fromisoformat(newest), 12)))
    if d.empty:
        return {}, newest
    out: dict[tuple[str, str], int] = {}
    for key, n in d.groupby("key").size().items():
        out[(key, "all")] = int(n)
    rounded = d["rooms"].round()
    for r in (3, 4, 5):
        for key, n in d[rounded == r].groupby("key").size().items():
            out[(key, str(r))] = int(n)
    return out, newest


def deal_count(counts: dict[tuple[str, str], int], key: str, rooms: str) -> int | None:
    """The deal count for a town key, or None when the deals data has no such town.

    The Tax Authority sometimes cuts a long name short, so a unique longer key that starts with the
    town's key counts as the same town.
    """
    if not key:
        return None
    if (key, "all") in counts:
        return counts.get((key, rooms), 0)
    longer = {k for k, size in counts if size == "all" and k.startswith(key) and len(key) >= 8}
    if len(longer) == 1:
        return counts.get((longer.pop(), rooms), 0)
    return None
