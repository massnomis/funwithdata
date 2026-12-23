"""Trust, coverage, market-activity and governance helpers for the dashboard.

Everything here is plain pandas and numpy, so it can be tested without Streamlit.
The goal is to make uncertainty visible: how many sales a figure rests on, how fresh it is,
how much is missing, whether the latest quarter is complete, and what the data cannot see.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

DEAL_GRADES = ("High", "Medium", "Low", "Insufficient")
STALE_DAYS = 90
RECENT_MONTHS = 12


def _frame(deals: pd.DataFrame) -> pd.DataFrame:
    if deals is None or is_empty(deals):
        return pd.DataFrame()
    d = deals.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d.dropna(subset=["date"])


def is_empty(deals: pd.DataFrame) -> bool:
    return deals is None or len(deals) == 0


def latest_date(deals: pd.DataFrame) -> pd.Timestamp | None:
    d = _frame(deals)
    return None if d.empty else pd.Timestamp(d["date"].max())


def partial_quarter(deals: pd.DataFrame, as_of: pd.Timestamp | None = None) -> bool:
    """True when the newest deal date falls before its calendar quarter ends."""
    d = _frame(deals)
    if d.empty:
        return False
    latest = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(d["date"].max())
    q = latest.to_period("Q")
    end = q.end_time.normalize()
    return latest.normalize() < end


def _missing(df: pd.DataFrame, col: str, numeric: bool = True) -> pd.Series:
    if col not in df.columns:
        return pd.Series(True, index=df.index)
    if numeric:
        v = pd.to_numeric(df[col], errors="coerce")
        return v.isna() | (v <= 0)
    return df[col].isna() | df[col].astype(str).str.strip().eq("")


def _robust_outlier_pct(ppm: pd.Series) -> float:
    x = pd.to_numeric(ppm, errors="coerce").dropna()
    if len(x) < 5:
        return 0.0
    med = float(x.median())
    if med <= 0:
        return 0.0
    mad = float((x - med).abs().median())
    scale = max(1.4826 * mad, 0.20 * med)
    return float(((x - med).abs() > 3.5 * scale).mean() * 100)


def _grade(n_recent: int, missing_year_pct: float, outlier_pct: float) -> str:
    if n_recent >= 100 and missing_year_pct <= 15 and outlier_pct <= 5:
        return "High"
    if n_recent >= 30 and missing_year_pct <= 30 and outlier_pct <= 10:
        return "Medium"
    if n_recent >= 10:
        return "Low"
    return "Insufficient"


def town_trust(deals: pd.DataFrame, town: str, as_of: pd.Timestamp | None = None) -> dict:
    """Trust snapshot for one town: sample, freshness, missingness and outlier share."""
    d = _frame(deals)
    if d.empty:
        return {"status": "no_data", "town": town, "grade": "Insufficient"}
    anchor = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(d["date"].max())
    town_d = d[d["settlement"].astype(str).eq(str(town))]
    if town_d.empty:
        return {
            "status": "no_town",
            "town": town,
            "grade": "Insufficient",
            "partial_quarter": partial_quarter(d, anchor),
        }
    return {"status": "ok", **_town_row(town_d, str(town), anchor, partial_quarter(d, anchor))}


def _town_row(town_d: pd.DataFrame, town: str, anchor: pd.Timestamp, partial: bool) -> dict:
    """The trust figures of one town. The badge and the table both use this, so they agree."""
    last = pd.Timestamp(town_d["date"].max())
    recent = town_d[town_d["date"].ge(anchor - pd.DateOffset(months=RECENT_MONTHS))]
    basis = recent if len(recent) >= 5 else town_d
    n_recent = int(len(recent))
    missing_year = float(_missing(basis, "year_built").mean() * 100)
    ppm = pd.to_numeric(basis.get("ppm"), errors="coerce")
    outlier_pct = _robust_outlier_pct(ppm)
    stale_days = int((anchor - last).days)
    return {
        "town": town,
        "n_12m": n_recent,
        "n_total": int(len(town_d)),
        "latest_date": last.date().isoformat(),
        "stale_days": stale_days,
        "stale": stale_days > STALE_DAYS,
        "median_ppm": float(ppm.median()) if ppm.notna().any() else np.nan,
        "missing_rooms_pct": float(_missing(basis, "rooms").mean() * 100),
        "missing_year_pct": missing_year,
        "missing_address_pct": float(_missing(basis, "addresses", numeric=False).mean() * 100),
        "outlier_pct": outlier_pct,
        "grade": _grade(n_recent, missing_year, outlier_pct),
        "partial_quarter": partial,
        "window_months": RECENT_MONTHS,
    }


TABLE_COLUMNS = (
    "settlement n_total n_12m latest_date stale_days stale median_ppm missing_rooms_pct "
    "missing_year_pct missing_address_pct outlier_pct grade partial_quarter"
).split()


def quality_table(deals: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per settlement with its trust figures, the same ones town_trust gives (cached by
    the UI)."""
    d = _frame(deals)
    if d.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    anchor = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(d["date"].max())
    partial = partial_quarter(d, anchor)
    rows = [
        {"settlement": town, **_town_row(group, town, anchor, partial)}
        for town, group in d.groupby(d["settlement"].astype(str))
    ]
    return (
        pd.DataFrame(rows)[TABLE_COLUMNS]
        .sort_values(["n_12m", "n_total"], ascending=False)
        .reset_index(drop=True)
    )


def activity_summary(
    deals: pd.DataFrame, town: str | None = None, months: int = 48
) -> pd.DataFrame:
    """Quarterly transaction activity by new/resale status.

    This is a *transaction-side proxy*. Active listings, days on market, asking prices,
    inventory and permits are not in the Tax Authority deal archive and are intentionally
    not invented here.
    """
    d = _frame(deals)
    if town is not None:
        d = d[d["settlement"].astype(str).eq(str(town))]
    if d.empty:
        return pd.DataFrame(
            columns=["quarter", "deals", "median_ppm", "new_share_pct", "resale_share_pct"]
        )
    latest = pd.Timestamp(d["date"].max())
    d = d[d["date"].ge(latest - pd.DateOffset(months=months))].copy()
    if d.empty:
        return pd.DataFrame(
            columns=["quarter", "deals", "median_ppm", "new_share_pct", "resale_share_pct"]
        )
    d["quarter"] = d["date"].dt.to_period("Q").dt.start_time
    status = (
        d["status"].astype(str) if "status" in d.columns else pd.Series("unknown", index=d.index)
    )
    d["_new"] = status.eq("new")
    d["_resale"] = status.eq("resale")
    g = d.groupby("quarter").agg(
        deals=("ppm", "size"),
        median_ppm=("ppm", "median"),
        new_share_pct=("_new", "mean"),
        resale_share_pct=("_resale", "mean"),
    )
    g["new_share_pct"] = g["new_share_pct"] * 100
    g["resale_share_pct"] = g["resale_share_pct"] * 100
    return g.reset_index().sort_values("quarter")


def activity_stats(deals: pd.DataFrame, town: str | None = None) -> dict:
    """Latest-year volume, change, new-build share and a plain caveat."""
    d = _frame(deals)
    if town is not None:
        d = d[d["settlement"].astype(str).eq(str(town))]
    if d.empty:
        return {}
    latest = pd.Timestamp(d["date"].max())
    recent = d[d["date"].ge(latest - pd.DateOffset(months=12))]
    prior = d[
        d["date"].ge(latest - pd.DateOffset(months=24))
        & d["date"].lt(latest - pd.DateOffset(months=12))
    ]
    status = recent.get("status", pd.Series("unknown", index=recent.index)).astype(str)
    return {
        "deals_12m": int(len(recent)),
        "deals_prior_12m": int(len(prior)),
        "volume_change_pct": ((len(recent) / len(prior) - 1) * 100) if len(prior) else np.nan,
        "new_share_pct": float(status.eq("new").mean() * 100) if len(recent) else np.nan,
        "avg_deals_per_quarter": float(len(recent) / 4) if len(recent) else np.nan,
        "proxy_note": (
            "Transaction-side activity only. Listings, days on market, asking prices, "
            "inventory, permits and completions are not in this archive."
        ),
    }


def anomaly_summary(deals: pd.DataFrame) -> dict:
    """Data-quality flags over the cleaned deal table."""
    d = _frame(deals)
    if d.empty:
        return {"rows": 0}
    ppm = pd.to_numeric(d.get("ppm"), errors="coerce")
    amount = pd.to_numeric(d.get("amount"), errors="coerce")
    area = pd.to_numeric(d.get("area_sqm"), errors="coerce")
    dup_cols = [
        c for c in ("date", "settlement", "addresses", "amount", "area_sqm") if c in d.columns
    ]
    dupes = int(d.duplicated(subset=dup_cols).sum()) if len(dup_cols) == 5 else 0
    return {
        "rows": int(len(d)),
        "ppm_out_of_bounds": int((ppm.lt(1_000) | ppm.gt(250_000)).sum()),
        "nonpositive_amount": int(amount.le(0).sum()),
        "nonpositive_area": int(area.le(0).sum()),
        "missing_rooms_pct": float(_missing(d, "rooms").mean() * 100),
        "missing_year_pct": float(_missing(d, "year_built").mean() * 100),
        "missing_address_pct": float(_missing(d, "addresses", numeric=False).mean() * 100),
        "suspect_duplicates": dupes,
        "partial_quarter": partial_quarter(d),
    }


def town_anomalies(deals: pd.DataFrame, town: str) -> dict:
    d = _frame(deals)
    d = d[d["settlement"].astype(str).eq(str(town))]
    if d.empty:
        return {"rows": 0}
    out = anomaly_summary(d)
    out["town"] = str(town)
    return out


def manifest(deals: pd.DataFrame, hedonic: dict | None = None, cpi_rows: int | None = None) -> dict:
    """Versioned dataset/source manifest for the governance and export panel."""
    d = _frame(deals)
    latest = latest_date(d)
    first = pd.Timestamp(d["date"].min()).date().isoformat() if not d.empty else None
    return {
        "manifest_version": "2026.1",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "datasets": [
            {
                "name": "deals",
                "schema": [
                    "date",
                    "settlement",
                    "settlement_code",
                    "addresses",
                    "nature",
                    "amount",
                    "area_sqm",
                    "ppm",
                    "rooms",
                    "year_built",
                    "gush",
                    "helka",
                ],
                "rows": int(len(d)),
                "first_date": first,
                "last_date": latest.date().isoformat() if latest is not None else None,
                "partial_quarter": partial_quarter(d),
                "source": "Israel Tax Authority / data.nadlan.gov.il / over.org.il archive",
            },
            {
                "name": "hedonic_model",
                "schema": ["generated_at", "coefficients", "top_town_premiums", "r2", "n_deals"],
                "rows": (hedonic or {}).get("n_deals"),
                "generated_at": (hedonic or {}).get("generated_at"),
                "r2": (hedonic or {}).get("r2"),
                "source": "build_hedonic.py fit on the deals table",
            },
            {
                "name": "cpi",
                "schema": ["date", "value"],
                "rows": cpi_rows,
                "source": "Central Bureau of Statistics, consumer price index (series 120010)",
            },
        ],
        "limitations": [
            "Declared sale prices; no floor, condition, view, parking or renovation detail.",
            "No active listings, asking prices, days on market, inventory, permits or completions.",
            "Neighbourhood polygons cover only part of the country; boundaries are approximate.",
            "Latest quarter is partial and the archive lags real-world signing dates.",
        ],
        "anomalies": anomaly_summary(d),
    }
