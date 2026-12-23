"""Read the deal archive and decide, row by row, what each price figure may use.

The archive is one row per registered deal. Nothing is deduplicated silently: every
row either counts toward a price statistic or carries one named reason it does not.
The reasons are applied in a fixed order, so the counts in the audit add up.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Deal types that mean a dwelling. "ד. מגורים", "מגורים" and "בית בודד" are how the
# tax office labels a residential unit or house; the other kinds (land, offices, shops,
# mixed use, "בניין" = whole building, holiday flats) are left out of the price metric.
HOME_KINDS = (
    "דירה בבית קומות",
    "דירת גן",
    "דירת גג",
    "ד. מגורים",
    "מגורים",
    "בית בודד",
    "קוטג' חד משפחתי",
    "קוטג' דו משפחתי",
    "קוטג' טורי",
)

# Plausibility limits. They are judgement calls, documented in the README and written
# into every audit so a reader can see exactly what was removed and why.
MIN_AREA_M2 = 10.0  # below this the area is a typo or a placeholder ("1")
MAX_AREA_M2 = 1000.0  # no single dwelling in the archive's Israeli market is larger
MIN_PRICE_PER_M2 = 1_000.0  # token or family transfers, not market prices
MAX_PRICE_PER_M2 = 200_000.0  # above this, the amount or the area is wrong
MIN_AMOUNT = 10_000.0  # ₪; below this a "sale" is a nominal transfer

# Order matters: each excluded row gets the first reason that applies.
REASONS = (
    "not_home",
    "partial_share",
    "date_unparseable",
    "no_settlement_code",
    "area_missing_or_implausible",
    "amount_implausible",
    "price_per_m2_implausible",
)
CLEAN = "clean"

NUMERIC = ("deal_amount", "declared_amount", "portion", "asset_area", "room_num", "year_built")


def read_archive(path: Path) -> pd.DataFrame:
    """Read every column as text first, so nothing is silently converted by pandas."""
    raw = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    return raw


def parse(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Typed copy of the archive plus a count of every value that failed to parse."""
    df = pd.DataFrame(index=raw.index)
    df["settlement_code"] = raw["settlement_code"].str.strip()
    df["settlement"] = raw["settlement"].str.strip()
    for col in ("gush", "chelka", "sub_chelka", "deal_nature"):
        df[col] = raw[col].str.strip()
    failures: dict[str, int] = {}

    deal_date = pd.to_datetime(raw["deal_date"], format="%d/%m/%Y", errors="coerce")
    failures["deal_date"] = int(deal_date.isna().sum())
    df["deal_date"] = deal_date
    df["deal_year"] = deal_date.dt.year

    for col in NUMERIC:
        values = pd.to_numeric(raw[col].replace("", np.nan), errors="coerce")
        blank = raw[col].eq("")
        failures[col] = int((values.isna() & ~blank).sum())
        df[col] = values

    # first_seen is a timestamp with mixed "+00" and "+00:00" suffixes; both are UTC.
    df["first_seen"] = pd.to_datetime(
        raw["first_seen"], utc=True, format="ISO8601", errors="coerce"
    )
    df["scraped_at"] = pd.to_datetime(
        raw["scraped_at"], utc=True, format="ISO8601", errors="coerce"
    )
    failures["first_seen"] = int(df["first_seen"].isna().sum())
    failures["scraped_at"] = int(df["scraped_at"].isna().sum())

    df["is_home"] = df["deal_nature"].isin(HOME_KINDS)
    return df, failures


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Add `price_reason` (the single reason a home sale is excluded, or CLEAN) and `ppm`."""
    area = df["asset_area"]
    amount = df["deal_amount"]
    ppm = amount / area.where(area > 0)

    reason = pd.Series(CLEAN, index=df.index, dtype=object)
    checks = [
        (~df["is_home"], "not_home"),
        (df["portion"] != 1.0, "partial_share"),
        (df["deal_date"].isna(), "date_unparseable"),
        (df["settlement_code"].eq(""), "no_settlement_code"),
        (~area.between(MIN_AREA_M2, MAX_AREA_M2), "area_missing_or_implausible"),
        (~(amount >= MIN_AMOUNT), "amount_implausible"),  # NaN amounts land here too
        (~ppm.between(MIN_PRICE_PER_M2, MAX_PRICE_PER_M2), "price_per_m2_implausible"),
    ]
    # Walk backwards so the earliest rule in REASONS overwrites the later ones.
    for mask, name in reversed(checks):
        reason = reason.mask(mask.fillna(True), name)

    out = df.copy()
    out["ppm"] = ppm
    out["price_reason"] = reason
    out["is_clean"] = reason.eq(CLEAN)
    return out


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read, deduplicate, type and classify. The stats dict goes into the audit as-is."""
    raw = read_archive(path)
    rows_read = len(raw)
    duplicate_full = int(raw.duplicated().sum())
    kept, dropped = dedupe(raw)
    typed, failures = parse(kept)
    stats = {
        "rows_read": rows_read,
        "duplicate_full_rows": duplicate_full,
        "duplicate_deal_keys_dropped": dropped,
        "rows_after_dedupe": len(kept),
        "parse_failures": failures,
    }
    return classify(typed), stats


# Columns that identify one registered deal. scraped_at and first_seen say when this
# archive saw the row, not what the deal is, so they are left out of the key.
DEAL_KEY = (
    "settlement_code",
    "settlement",
    "gush",
    "chelka",
    "sub_chelka",
    "deal_date",
    "deal_amount",
    "declared_amount",
    "deal_nature",
    "portion",
    "year_built",
    "asset_area",
    "room_num",
)


def dedupe(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep the first copy of each deal. Returns the kept rows and how many were dropped."""
    kept = raw.drop_duplicates(subset=list(DEAL_KEY), keep="first")
    return kept, len(raw) - len(kept)
