"""Analytical building blocks for the professional upgrade.

Plain pandas/numpy so every function can be tested without Streamlit:
seasonality adjustment, mix-adjusted town indices, hedonic driver decomposition,
characteristics-adjusted fair-value gaps, and rebased comparison baskets.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _frame(deals: pd.DataFrame) -> pd.DataFrame:
    if deals is None or len(deals) == 0:
        return pd.DataFrame()
    d = deals.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    return d.dropna(subset=["date"])


def seasonal_adjust(
    series: pd.DataFrame,
    date_col: str = "quarter",
    value_col: str = "median_ppm",
) -> pd.DataFrame:
    """Remove the average calendar-quarter effect from a quarterly series.

    Each observation is divided by its ratio to a centered four-quarter median; the median
    ratio per calendar quarter is the seasonal factor. Factors are normalised to a geometric
    mean of one so the adjusted series stays on the original level.
    """
    out = series.copy()
    if out.empty or date_col not in out.columns or value_col not in out.columns:
        out["seasonal_factor"] = 1.0
        out["seasonal_value"] = out[value_col] if value_col in out.columns else np.nan
        return out
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out = out.sort_values(date_col)
    values = pd.to_numeric(out[value_col], errors="coerce")
    base = values.rolling(4, center=True, min_periods=2).median()
    ratio = values / base.where(base > 0)
    qtr = out[date_col].dt.quarter
    factors = ratio.groupby(qtr).median()
    if factors.dropna().empty:
        factors = pd.Series(1.0, index=[1, 2, 3, 4])
    factors = factors.reindex([1, 2, 3, 4]).fillna(1.0).clip(lower=0.5, upper=2.0)
    if (factors > 0).all():
        geo = float(np.exp(np.log(factors).mean()))
        if geo > 0:
            factors = factors / geo
    out["seasonal_factor"] = qtr.map(factors).fillna(1.0).to_numpy()
    out["seasonal_value"] = values.to_numpy() / out["seasonal_factor"].to_numpy()
    return out


def mix_adjusted_index(
    deals: pd.DataFrame,
    town: str,
    min_deals: int = 30,
    min_per_quarter: int = 5,
) -> dict | None:
    """Hedonic mix-adjusted quarterly index for one town.

    Regresses log ₪/m² on log area, rooms, age, new/planned status and quarter dummies.
    The quarter coefficients are the index (first retained quarter = 1), so a changing mix
    of apartment sizes, rooms and ages no longer moves the index by itself.
    """
    d = _frame(deals)
    if d.empty:
        return None
    d = d[d["settlement"].astype(str).eq(str(town))].copy()
    for col in ("ppm", "area_sqm", "rooms", "year_built"):
        if col not in d.columns:
            return None
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["ppm", "area_sqm", "rooms", "year_built"])
    d = d[
        d["ppm"].between(1_000, 250_000)
        & d["area_sqm"].between(15, 500)
        & d["rooms"].between(1, 10)
    ].copy()
    d["deal_year"] = d["date"].dt.year
    d = d[d["year_built"].between(1900, d["deal_year"] + 5)]
    if len(d) < min_deals:
        return None
    d["quarter"] = d["date"].dt.to_period("Q").dt.start_time
    counts = d.groupby("quarter").size()
    keep_q = counts[counts >= min_per_quarter].index
    d = d[d["quarter"].isin(keep_q)]
    quarters = sorted(d["quarter"].unique())
    if len(quarters) < 2 or len(d) < min_deals:
        return None
    d["log_ppm"] = np.log(d["ppm"])
    d["log_area"] = np.log(d["area_sqm"]) - np.log(d["area_sqm"].median())
    d["rooms_c"] = d["rooms"] - d["rooms"].median()
    d["age_dec"] = (d["deal_year"] - d["year_built"]).clip(lower=0, upper=120) / 10.0
    d["new_flag"] = (d["year_built"] >= d["deal_year"]).astype(float)
    base = quarters[0]
    x_parts = [
        np.ones(len(d)),
        d["log_area"].to_numpy(float),
        d["rooms_c"].to_numpy(float),
        d["age_dec"].to_numpy(float),
        d["new_flag"].to_numpy(float),
    ]
    q_cols = {}
    for q in quarters[1:]:
        flag = d["quarter"].eq(q).astype(float).to_numpy()
        q_cols[q] = len(x_parts)
        x_parts.append(flag)
    x = np.column_stack(x_parts)
    y = d["log_ppm"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    resid = y - pred
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    # Approximate standard errors for quarter effects.
    dof = max(len(y) - x.shape[1], 1)
    sigma2 = ss_res / dof
    try:
        cov = sigma2 * np.linalg.pinv(x.T @ x)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.zeros(x.shape[1])
    rows = [
        {"quarter": base, "index": 1.0, "low": 1.0, "high": 1.0, "deals": int(counts.get(base, 0))}
    ]
    for q in quarters[1:]:
        j = q_cols[q]
        est = math.exp(float(beta[j]))
        lo = math.exp(float(beta[j] - 1.96 * se[j]))
        hi = math.exp(float(beta[j] + 1.96 * se[j]))
        rows.append(
            {
                "quarter": q,
                "index": est,
                "low": min(lo, est),
                "high": max(hi, est),
                "deals": int(counts.get(q, 0)),
            }
        )
    return {
        "index": pd.DataFrame(rows),
        "n": int(len(d)),
        "r2": float(r2),
        "base": base,
        "attributes": {
            "area_elasticity": float(beta[1]),
            "rooms_coef": float(beta[2]),
            "age_decade_coef": float(beta[3]),
            "new_coef": float(beta[4]),
        },
    }


def driver_decomposition(
    hedonic: dict,
    area: float,
    rooms: float,
    year_built: int,
    deal_year: int = 2026,
    town_premium_pct: float = 0.0,
    reference_area: float = 97.0,
    reference_rooms: float = 4.0,
    reference_year_built: int = 2010,
) -> dict:
    """Break a valuation into hedonic factors relative to a plain reference flat."""
    c = (hedonic or {}).get("coefficients") or {}
    area_el = float(c.get("area_elasticity", 0.74))
    room_pct = float(c.get("extra_room_pct", 4.3)) / 100
    older_pct = float(c.get("per_decade_older_pct", -4.1)) / 100
    new_pct = float(c.get("new_or_planned_pct", -3.9)) / 100

    area_log = area_el * math.log(max(float(area), 1.0) / reference_area)
    room_log = math.log1p(room_pct) * (float(rooms) - reference_rooms)
    age_diff_decades = (reference_year_built - float(year_built)) / 10.0
    age_log = math.log1p(older_pct) * age_diff_decades
    new_log = math.log1p(new_pct) if int(year_built) >= int(deal_year) else 0.0
    town_log = math.log1p(float(town_premium_pct) / 100)

    def pct(v: float) -> float:
        return (math.exp(v) - 1) * 100

    parts = [
        {"factor": "Area vs 97 m²", "effect_pct": pct(area_log)},
        {"factor": "Rooms vs 4", "effect_pct": pct(room_log)},
        {"factor": "Age vs built 2010", "effect_pct": pct(age_log)},
        {"factor": "New / planned", "effect_pct": pct(new_log)},
        {"factor": "Town premium", "effect_pct": pct(town_log)},
    ]
    total = pct(area_log + room_log + age_log + new_log + town_log)
    return {
        "factors": parts,
        "total_premium_pct": total,
        "reference": {
            "area": reference_area,
            "rooms": reference_rooms,
            "year_built": reference_year_built,
        },
    }


def town_premium_from_hedonic(hedonic: dict, town: str) -> float | None:
    for row in (
        (hedonic or {}).get("town_premiums") or (hedonic or {}).get("top_town_premiums") or []
    ):
        if str(row.get("town")) == str(town):
            return float(row.get("premium_pct"))
    return None


def raw_town_premium(deals: pd.DataFrame, town: str, months: int = 24) -> float | None:
    """Median ₪/m² in the town vs the national median over the same recent window."""
    d = _frame(deals)
    if d.empty:
        return None
    latest = pd.Timestamp(d["date"].max())
    d = d[d["date"].ge(latest - pd.DateOffset(months=months))]
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    town_ppm = d.loc[d["settlement"].astype(str).eq(str(town)), "ppm"].median()
    nat_ppm = d["ppm"].median()
    if pd.isna(town_ppm) or pd.isna(nat_ppm) or nat_ppm <= 0:
        return None
    return float((town_ppm / nat_ppm - 1) * 100)


def fair_value_table(deals: pd.DataFrame, min_sales: int = 25, months: int = 24) -> pd.DataFrame:
    """Characteristics-adjusted value gap per town vs comparable towns.

    Cross-town regression on recent town medians: log ₪/m² ~ log area + rooms + age + new share.
    A positive gap means the town is expensive relative to towns with similar housing stock.
    """
    d = _frame(deals)
    cols = [
        "town",
        "deals",
        "median_ppm",
        "median_area",
        "median_rooms",
        "median_year",
        "new_share_pct",
        "expected_ppm",
        "gap_pct",
    ]
    if d.empty:
        return pd.DataFrame(columns=cols)
    latest = pd.Timestamp(d["date"].max())
    d = d[d["date"].ge(latest - pd.DateOffset(months=months))].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    for col in ("ppm", "area_sqm", "rooms", "year_built"):
        d[col] = pd.to_numeric(d.get(col), errors="coerce")
    d["deal_year"] = d["date"].dt.year
    d["is_new"] = d["year_built"].ge(d["deal_year"]).astype(float)
    g = (
        d.groupby(d["settlement"].astype(str), observed=True)
        .agg(
            deals=("ppm", "size"),
            median_ppm=("ppm", "median"),
            median_area=("area_sqm", "median"),
            median_rooms=("rooms", lambda s: s[s > 0].median()),
            median_year=("year_built", lambda s: s[s.between(1900, 2030)].median()),
            new_share_pct=("is_new", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
        .rename(columns={"settlement": "town"})
    )
    g = g[g["deals"].ge(min_sales)]
    g = g.dropna(subset=["median_ppm", "median_area", "median_rooms", "median_year"])
    g = g[(g["median_ppm"] > 0) & (g["median_area"] > 0)]
    if len(g) < 8:
        return pd.DataFrame(columns=cols)
    y = np.log(g["median_ppm"].to_numpy(float))
    area = np.log(g["median_area"].to_numpy(float))
    rooms = g["median_rooms"].to_numpy(float)
    age = (latest.year - g["median_year"].to_numpy(float)) / 10.0
    new = g["new_share_pct"].to_numpy(float) / 100.0
    x = np.column_stack([np.ones(len(g)), area, rooms, age, new])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    g["expected_ppm"] = np.exp(pred)
    g["gap_pct"] = (np.exp(y - pred) - 1) * 100
    return g.sort_values("gap_pct", ascending=False).reset_index(drop=True)


def comparison_basket(
    deals: pd.DataFrame,
    towns: list[str],
    min_per_quarter: int = 5,
) -> pd.DataFrame:
    """Quarterly median ₪/m² for several towns, each rebased to 100 at its first usable quarter."""
    d = _frame(deals)
    if d.empty or not towns:
        return pd.DataFrame()
    d = d[d["settlement"].astype(str).isin([str(t) for t in towns])].copy()
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d["quarter"] = d["date"].dt.to_period("Q").dt.start_time
    g = (
        d.groupby(["quarter", "settlement"], observed=True)
        .agg(n=("ppm", "size"), median_ppm=("ppm", "median"))
        .reset_index()
    )
    g = g[g["n"].ge(min_per_quarter)]
    if g.empty:
        return pd.DataFrame()
    wide = g.pivot(index="quarter", columns="settlement", values="median_ppm").sort_index()
    rebased = wide.copy().astype(float)
    for col in rebased.columns:
        first = rebased[col].first_valid_index()
        if first is not None and pd.notna(rebased.at[first, col]) and rebased.at[first, col] > 0:
            rebased[col] = rebased[col] / rebased.at[first, col] * 100
    return rebased


def address_history(
    deals: pd.DataFrame,
    town: str,
    query: str,
    months: int = 120,
    limit: int = 100,
) -> pd.DataFrame:
    """Declared sales in one town whose address contains ``query`` (case-insensitive substring)."""
    d = _frame(deals)
    cols = ["date", "addresses", "area_sqm", "rooms", "year_built", "amount", "ppm"]
    if d.empty or not str(query or "").strip() or "addresses" not in d.columns:
        return pd.DataFrame(columns=cols)
    d = d[d["settlement"].astype(str).eq(str(town))].copy()
    if d.empty:
        return pd.DataFrame(columns=cols)
    q = str(query).strip().lower()
    d = d[d["addresses"].astype(str).str.lower().str.contains(q, regex=False)]
    latest = pd.Timestamp(d["date"].max()) if not d.empty else None
    if latest is not None:
        d = d[d["date"].ge(latest - pd.DateOffset(months=months))]
    keep = [c for c in cols if c in d.columns]
    return d.sort_values("date", ascending=False)[keep].head(int(limit)).reset_index(drop=True)
