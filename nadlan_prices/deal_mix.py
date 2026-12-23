"""What the Tax Authority recorded in a town, sorted into the kinds Pro does and does not price.

Pro values whole, home-type sales only. Everything else is kept out of the numbers, and this
module makes that visible: partial shares, parking, storage, business and land, with counts and
medians, so a reader sees what was left out and why.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date

import pandas as pd
from deals import APARTMENT_NATURES, full_share, sales_table

PARKING = {"חניה"}
STORAGE = {"מחסנים", "מחסן"}
LAND = {"קרקע", "ללא תיכנון", "קבוצת רכישה - קרקע מ"}
BUSINESS = {
    "משרד",
    "חנות",
    "תעשיה",
    "מלאכה",
    "מסחרי + מגורים",
    "מסחרי + משרדים",
    "משרדים + מגורים",
    "מלונאות",
    "קומבינציה",
}
WHOLE_BUILDING = {"בניין"}

CATEGORIES = (
    ("priced", "Homes priced in Pro"),
    ("partial", "Partial share of a home"),
    ("parking", "Parking"),
    ("storage", "Storage"),
    ("business", "Business and mixed use"),
    ("land", "Land and planning"),
    ("building", "Whole building"),
    ("other", "Other"),
)


def category(nature: object, whole: bool) -> str:
    """One category per deal. A partial share is its own kind, whatever the nature."""
    if not whole:
        return "partial"
    text = "" if nature is None or (isinstance(nature, float) and pd.isna(nature)) else str(nature)
    # Same rule as deals.apartments(), so this table and the Pro numbers agree.
    if text in APARTMENT_NATURES or re.search("קוטג|דירה", text):
        return "priced"
    if text in PARKING:
        return "parking"
    if text in STORAGE:
        return "storage"
    if text in BUSINESS:
        return "business"
    if text in LAND:
        return "land"
    if text in WHOLE_BUILDING:
        return "building"
    return "other"


def load_raw(conn: sqlite3.Connection, town: str, since: date) -> pd.DataFrame:
    """Every recorded sale in one town since ``since``, before any filtering."""
    return pd.read_sql_query(
        f"SELECT date, amount, nature, area_sqm, portion_fraction FROM {sales_table(conn)} "
        "WHERE settlement = ? AND date >= ?",
        conn,
        params=[town, since.isoformat()],
    )


def mix_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Counts and medians per category, in the order of CATEGORIES."""
    if raw.empty:
        return pd.DataFrame(
            columns=["Kind", "Deals", "Median sale ₪", "Median ₪/m²", "Used in Pro"]
        )
    df = raw.copy()
    whole = full_share(df["portion_fraction"]).fillna(True).astype(bool)
    df["kind"] = [category(n, w) for n, w in zip(df["nature"], whole, strict=False)]
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["area"] = pd.to_numeric(df["area_sqm"], errors="coerce")
    df["ppm"] = df["amount"] / df["area"].where(df["area"] > 0)
    rows = []
    for key, label in CATEGORIES:
        part = df[df["kind"].eq(key)]
        rows.append(
            {
                "Kind": label,
                "Deals": int(len(part)),
                "Median sale ₪": float(part["amount"].median()) if len(part) else None,
                "Median ₪/m²": float(part["ppm"].median()) if part["ppm"].notna().any() else None,
                "Used in Pro": "Yes" if key == "priced" else "No",
            }
        )
    return pd.DataFrame(rows)
