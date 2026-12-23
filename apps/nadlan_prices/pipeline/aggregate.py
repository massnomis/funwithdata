"""Turn classified deals into the small tables the app reads.

Every table keeps its counts next to each median, so a reader can see how many clean
sales stand behind a figure. A median is only marked reliable with at least MIN_CLEAN
clean sales in the period.
"""

from __future__ import annotations

import pandas as pd

MIN_CLEAN = 5


def latest_full_year(deals: pd.DataFrame) -> int:
    """The last calendar year whose deals run to December in the archive.

    The archive reaches into the current year, so the newest year is usually partial.
    """
    last = deals["deal_date"].max()
    year = int(last.year)
    if last.month == 12 and last.day >= 28:
        return year
    return year - 1


def _summary(clean: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    grouped = clean.groupby(keys, observed=True)
    out = grouped.agg(
        clean_sales=("ppm", "size"),
        median_price_nis=("deal_amount", "median"),
        median_ppm_nis=("ppm", "median"),
        p25_ppm_nis=("ppm", lambda s: s.quantile(0.25)),
        p75_ppm_nis=("ppm", lambda s: s.quantile(0.75)),
        median_area_m2=("asset_area", "median"),
    )
    out["reliable"] = out["clean_sales"] >= MIN_CLEAN
    return out.round(
        {
            "median_price_nis": 0,
            "median_ppm_nis": 0,
            "p25_ppm_nis": 0,
            "p75_ppm_nis": 0,
            "median_area_m2": 1,
        }
    )


def _counts(deals: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return deals.groupby(keys, observed=True).agg(
        all_deals=("deal_amount", "size"),
        home_deals=("is_home", "sum"),
    )


def locality_year(deals: pd.DataFrame) -> pd.DataFrame:
    keys = ["settlement_code", "deal_year"]
    counts = _counts(deals, keys)
    clean = deals[deals["is_clean"]]
    summary = _summary(clean, keys)
    out = counts.join(summary, how="left").reset_index()
    out["clean_sales"] = out["clean_sales"].fillna(0).astype(int)
    out["reliable"] = out["reliable"].fillna(False).astype(bool)
    return out.rename(columns={"deal_year": "year"}).sort_values(["settlement_code", "year"])


def locality_all_time(deals: pd.DataFrame, latest: int) -> pd.DataFrame:
    keys = ["settlement_code"]
    counts = _counts(deals, keys)
    clean = deals[deals["is_clean"]]
    summary = _summary(clean, keys).add_prefix("all_")
    recent = deals[deals["is_clean"] & deals["deal_year"].eq(latest)]
    recent_summary = _summary(recent, keys).add_prefix(f"y{latest}_")
    out = counts.join(summary, how="left").join(recent_summary, how="left").reset_index()
    out["first_deal_year"] = (
        deals.groupby("settlement_code")["deal_year"]
        .min()
        .reindex(out["settlement_code"])
        .to_numpy()
    )
    out["last_deal_year"] = (
        deals.groupby("settlement_code")["deal_year"]
        .max()
        .reindex(out["settlement_code"])
        .to_numpy()
    )
    return out


def group_year(deals: pd.DataFrame, by: str) -> pd.DataFrame:
    """Same measures grouped by any column (district, subdistrict, or nothing for the nation)."""
    keys = [by, "deal_year"] if by else ["deal_year"]
    counts = _counts(deals, keys)
    clean = deals[deals["is_clean"]]
    summary = _summary(clean, keys)
    out = counts.join(summary, how="left").reset_index()
    out["clean_sales"] = out["clean_sales"].fillna(0).astype(int)
    out["reliable"] = out["reliable"].fillna(False).astype(bool)
    return out.rename(columns={"deal_year": "year"})


def reasons_table(deals: pd.DataFrame) -> pd.DataFrame:
    """Home sales only: how many were excluded by each rule, in the order the rules apply."""
    from .clean import CLEAN, REASONS

    homes = deals[deals["is_home"]]
    counts = homes["price_reason"].value_counts()
    rows = []
    for name in REASONS[1:] + (CLEAN,):
        rows.append({"reason": name, "rows": int(counts.get(name, 0))})
    return pd.DataFrame(rows)
