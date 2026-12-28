"""Pro analysis: valuation, repeat-sales indices, investment scenarios, risk, and watchlists.

The functions above ``render`` are plain pandas/numpy so they can be tested without Streamlit.
Everything is built from the same cleaned resale-deal table the Sales breakdown tab uses;
estimates are based on declared prices and are decision support, not a formal appraisal.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sqlite3
from datetime import date, datetime
from pathlib import Path

import analytics
import macro
import numpy as np
import pandas as pd
import portfolio
import present as pr
import proximity
import quality
import workspace

HERE = Path(__file__).resolve().parent
DATA = HERE / "history_data"
HEDONIC_FILE = HERE / "sources" / "hedonic.json"
WATCHLIST_PATH = Path(os.environ.get("NADLAN_WATCHLIST", HERE / "data" / "pro_watchlist.json"))
MIN_COMP_SALES = 5
COMP_MONTHS = 36

# Israel purchase-tax brackets for a single home (2025 thresholds). The UI shows the estimate
# as an editable field so a change in the annual thresholds never silently misprices a deal.
PURCHASE_TAX_BRACKETS = [
    (1_978_745, 0.00),
    (2_372_955, 0.035),
    (6_055_070, 0.05),
    (20_183_565, 0.08),
    (math.inf, 0.10),
]


def _hedonic() -> dict:
    try:
        return json.loads(HEDONIC_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _log_coefficients() -> dict[str, float]:
    """Convert the published percentage effects in hedonic.json to log-price coefficients."""
    c = _hedonic().get("coefficients") or {}
    pct = lambda key, default: float(c.get(key, default)) / 100  # noqa: E731
    return {
        "area": float(c.get("area_elasticity", 0.72)),
        "room": math.log1p(pct("extra_room_pct", 2.7)),
        "age_decade": math.log1p(pct("per_decade_older_pct", -4.1)),
        "new": math.log1p(pct("new_or_planned_pct", -5.2)),
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    values = np.asarray(values, dtype=float)[order]
    weights = np.asarray(weights, dtype=float)[order]
    total = weights.sum()
    if total <= 0:
        return float(np.quantile(values, q))
    cum = np.cumsum(weights) / total
    return float(np.interp(q, cum, values))


def _quarter_trend(town_all: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """Trailing four-quarter median ₪/m² for the town, indexed by quarter start."""
    window = town_all.loc[town_all["date"] <= as_of, ["quarter", "ppm"]].copy()
    window["ppm"] = pd.to_numeric(window["ppm"], errors="coerce")
    window = window.dropna(subset=["quarter", "ppm"])
    q = window.groupby("quarter")["ppm"].median().sort_index()
    return q.rolling(4, min_periods=1).median()


def _comps_for_town(
    town_all: pd.DataFrame,
    rooms: float | None,
    area: float | None,
    year_built: float | None,
    as_of: pd.Timestamp,
    exclude: object | None = None,
    months: int = COMP_MONTHS,
    max_comps: int = 25,
    hood: str | None = None,
) -> dict:
    if town_all.empty:
        return {"status": "no_town", "n": 0, "comps": pd.DataFrame()}
    as_of = pd.Timestamp(as_of)
    pool = town_all[
        town_all["date"].le(as_of) & town_all["date"].ge(as_of - pd.DateOffset(months=months))
    ].copy()
    if exclude is not None:
        pool = pool.drop(index=exclude, errors="ignore")
    if hood is not None:
        # Comparables come from one neighbourhood; the time trend below still uses the whole town.
        pool = pool[pool["hood"].eq(hood)] if "hood" in pool else pool.iloc[0:0]
        # Below the minimum the widening loop would still return an estimate from a handful of sales.
        if len(pool) < MIN_COMP_SALES:
            return {"status": "no_comps", "n": 0, "comps": pd.DataFrame()}
    if pool.empty:
        return {"status": "no_comps", "n": 0, "comps": pd.DataFrame()}
    # Never let corrupt rows poison weights or the estimate (production frames are pre-cleaned).
    pool["amount"] = pd.to_numeric(pool["amount"], errors="coerce")
    pool["area_sqm"] = pd.to_numeric(pool["area_sqm"], errors="coerce")
    pool = pool[pool["amount"].gt(0) & pool["area_sqm"].gt(0) & pool["date"].notna()]
    if pool.empty:
        return {"status": "no_comps", "n": 0, "comps": pd.DataFrame()}

    area_ok = pd.notna(area) and float(area) > 0
    rooms_ok = pd.notna(rooms) and float(rooms) > 0
    # Widen the comparable window if a narrow slice has too few sales.
    attempts = [(0.75, 1.30, 0.6), (0.60, 1.50, 1.1), (None, None, None)]
    chosen = None
    for lo, hi, room_tol in attempts:
        cand = pool
        if area_ok and lo is not None:
            cand = cand[cand["area_sqm"].between(float(area) * lo, float(area) * hi)]
        if rooms_ok and room_tol is not None:
            cand = cand[
                (pd.to_numeric(cand["rooms"], errors="coerce") - float(rooms)).abs().le(room_tol)
            ]
        if len(cand) >= MIN_COMP_SALES:
            chosen = cand
            break
        if lo is None and hi is None and len(cand):
            chosen = cand
            break
    if chosen is None or chosen.empty:
        return {"status": "no_comps", "n": 0, "comps": pd.DataFrame()}
    comps = chosen.copy()

    trend = _quarter_trend(town_all, as_of).dropna()
    if len(trend):
        reference = float(trend.iloc[-1])
    else:
        reference = float((comps["amount"] / comps["area_sqm"]).median())
    coef = _log_coefficients()
    subj_year = float(year_built) if pd.notna(year_built) and float(year_built) > 0 else None
    comp_years = pd.to_numeric(comps["year_built"], errors="coerce").where(lambda s: s > 0)
    median_age = float((comps["deal_year"] - comp_years).clip(0, 60).median())
    if pd.isna(median_age):
        median_age = 25.0
    comp_age = (comps["deal_year"] - comp_years).clip(0, 60).fillna(median_age)
    comp_new = (comp_years > comps["deal_year"]).astype(float)
    subj_age = min(max(0.0, as_of.year - subj_year), 60.0) if subj_year else median_age
    subj_new = 1.0 if subj_year and subj_year > as_of.year else 0.0

    log_adj = np.zeros(len(comps), dtype=float)
    if area_ok:
        log_adj += coef["area"] * np.log(float(area) / comps["area_sqm"].to_numpy(float))
    if rooms_ok:
        log_adj += coef["room"] * (
            float(rooms)
            - pd.to_numeric(comps["rooms"], errors="coerce").fillna(rooms).to_numpy(float)
        )
    log_adj += coef["age_decade"] * ((subj_age - comp_age.to_numpy(float)) / 10.0)
    log_adj += coef["new"] * (subj_new - comp_new.to_numpy(float))
    qtrend = comps["quarter"].map(trend).fillna(reference)
    time_factor = (reference / qtrend.where(qtrend > 0)).fillna(1.0).to_numpy(float)
    adjusted = comps["amount"].to_numpy(float) * np.exp(log_adj) * time_factor

    days = np.maximum((as_of - comps["date"]).dt.days.to_numpy(float), 0)
    recency = np.exp(-days / 365.0 / 1.5)
    area_w = (
        np.exp(-((np.log(comps["area_sqm"].to_numpy(float) / float(area))) ** 2) / 0.15**2)
        if area_ok
        else 1.0
    )
    age_w = np.exp(-(((comp_age.to_numpy(float) - subj_age) / 25.0) ** 2))
    weights = recency * area_w * age_w
    weights = np.nan_to_num(weights, nan=1e-9, posinf=1e-9, neginf=1e-9)
    weights = np.maximum(weights, 1e-9)

    estimate = _weighted_quantile(adjusted, weights, 0.5)
    low = _weighted_quantile(adjusted, weights, 0.1)
    high = _weighted_quantile(adjusted, weights, 0.9)
    n = len(comps)
    spread = (high - low) / estimate if estimate else math.inf
    confidence = (
        "high" if n >= 20 and spread <= 0.35 else ("medium" if n >= 8 and spread <= 0.60 else "low")
    )
    comps["adjusted"] = adjusted
    comps["time_factor"] = time_factor
    comps["weight"] = weights
    comps["adj_log"] = log_adj
    comps = comps.sort_values(["weight", "date"], ascending=[False, False])
    return {
        "status": "ok",
        "estimate": float(estimate),
        "low": float(low),
        "high": float(high),
        "ppm": float(estimate / float(area)) if area_ok else float("nan"),
        "n": n,
        "confidence": confidence,
        "comps": comps.head(max_comps),
        "as_of": as_of,
    }


def valuation_comps(
    deals: pd.DataFrame,
    town: str,
    rooms: float | None,
    area: float | None,
    year_built: float | None,
    as_of: pd.Timestamp | None = None,
    exclude: object | None = None,
    months: int = COMP_MONTHS,
    max_comps: int = 25,
    hood: str | None = None,
) -> dict:
    """Comparable-sales estimate for a home in ``town``, with time and attribute adjustments.

    ``hood`` limits the comparables to one neighbourhood (needs a ``hood`` column, see hoods_deals).
    """
    town_all = deals[deals["settlement"].astype(str).eq(str(town))]
    as_of = (
        pd.Timestamp(as_of)
        if as_of is not None
        else (town_all["date"].max() if not town_all.empty else pd.Timestamp.today())
    )
    return _comps_for_town(
        town_all,
        rooms,
        area,
        year_built,
        as_of,
        exclude=exclude,
        months=months,
        max_comps=max_comps,
        hood=hood,
    )


def valuation_backtest(
    deals: pd.DataFrame, town: str, months: int = 12, max_sample: int = 80
) -> dict:
    """Out-of-sample-style check: value recent sales from earlier sales and report the error."""
    town_all = deals[deals["settlement"].astype(str).eq(str(town))]
    if town_all.empty:
        return {"n": 0}
    latest = town_all["date"].max()
    test = town_all[town_all["date"].ge(latest - pd.DateOffset(months=months))]
    test = test[pd.to_numeric(test["amount"], errors="coerce").gt(0)]
    if test.empty:
        return {"n": 0}
    if len(test) > max_sample:
        test = test.sample(n=max_sample, random_state=7)
    rows = []
    for idx, row in test.iterrows():
        actual = float(row["amount"])
        # Use the day before the sale so only strictly earlier sales (and earlier trend) are used.
        res = _comps_for_town(
            town_all,
            row["rooms"],
            row["area_sqm"],
            row["year_built"],
            row["date"] - pd.Timedelta(days=1),
            exclude=idx,
        )
        if res.get("status") != "ok":
            continue
        est = float(res["estimate"])
        rows.append(
            {
                "date": row["date"],
                "actual": actual,
                "estimate": est,
                "low": res["low"],
                "high": res["high"],
                "abs_pct": abs(est - actual) / actual if actual else np.nan,
                "covered": res["low"] <= actual <= res["high"],
                "n_comps": res["n"],
            }
        )
    if not rows:
        return {"n": 0}
    out = pd.DataFrame(rows)
    return {
        "n": len(out),
        "median_abs_pct": float(out["abs_pct"].median()),
        "within_10_pct": float((out["abs_pct"] <= 0.10).mean()),
        "within_20_pct": float((out["abs_pct"] <= 0.20).mean()),
        "interval_coverage": float(out["covered"].mean()),
        "median_comps": float(out["n_comps"].median()),
        "details": out,
    }


def quarterly_stats(deals: pd.DataFrame, town: str, months: int = 48) -> pd.DataFrame:
    """Quarterly medians, approximate 95% bands, rolling trend and volume for one town."""
    d = deals[deals["settlement"].astype(str).eq(str(town))].copy()
    if d.empty:
        return pd.DataFrame()
    latest = d["date"].max()
    d = d[d["date"].ge(latest - pd.DateOffset(months=months))]
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("quarter").agg(
        deals=("amount", "size"),
        median_ppm=("ppm", "median"),
        median_amount=("amount", "median"),
        std_ppm=("ppm", "std"),
    )
    g = g.reset_index().sort_values("quarter")
    n = g["deals"].to_numpy(float)
    # With one sale the spread is unknown, so the band is missing (not a zero-width interval).
    se = 1.253 * g["std_ppm"].to_numpy(float) / np.sqrt(np.maximum(n, 1))
    g["low"] = g["median_ppm"] - 1.96 * se
    g["high"] = g["median_ppm"] + 1.96 * se
    g["rolling_4q"] = g["median_ppm"].rolling(4, min_periods=1).median()
    g["low"] = g["low"].clip(lower=0)
    return g


def town_momentum(deals: pd.DataFrame, town: str) -> dict:
    """Latest four-quarter median vs the previous four quarters, and volume change."""
    d = deals[deals["settlement"].astype(str).eq(str(town))]
    if d.empty:
        return {}
    latest = d["date"].max()
    recent = d[d["date"].ge(latest - pd.DateOffset(months=12))]
    prior = d[
        d["date"].ge(latest - pd.DateOffset(months=24))
        & d["date"].lt(latest - pd.DateOffset(months=12))
    ]
    if len(recent) < 5 or len(prior) < 5:
        return {"recent_n": len(recent), "prior_n": len(prior), "change_pct": np.nan}
    med_r, med_p = recent["ppm"].median(), prior["ppm"].median()
    return {
        "recent_n": len(recent),
        "prior_n": len(prior),
        "median_ppm": med_r,
        "prior_ppm": med_p,
        "change_pct": (med_r / med_p - 1) * 100 if med_p else np.nan,
        "volume_change_pct": (len(recent) / len(prior) - 1) * 100 if len(prior) else np.nan,
    }


def repeat_sales_index(deals: pd.DataFrame, town: str) -> dict | None:
    """Quarterly repeat-sales index for the same address/area/rooms/build year in one town."""
    d = deals[deals["settlement"].astype(str).eq(str(town))]
    d = d[pd.to_numeric(d["amount"], errors="coerce").gt(0)]
    keys = ["settlement", "addresses", "area_sqm", "rooms_b", "year_built"]
    d = d.dropna(subset=keys).sort_values(keys + ["date"])
    if len(d) < 10:
        return None
    g = d.groupby(keys, observed=True)
    d = d.assign(
        prev_date=g["date"].shift(),
        prev_amount=g["amount"].shift(),
        prev_quarter=g["quarter"].shift(),
    )
    p = d[d["prev_date"].notna()].copy()
    p["days"] = (p["date"] - p["prev_date"]).dt.days
    p = p[p["days"].ge(60)]
    if len(p) < 8:
        return None
    p["log_ret"] = np.log(p["amount"] / p["prev_amount"])
    p["annual_ret"] = p["log_ret"] / (p["days"] / 365.25)
    p = p[p["annual_ret"].between(-0.45, 0.55)]
    if len(p) < 8:
        return None
    p["q1"] = pd.to_datetime(p["prev_quarter"])
    p["q2"] = pd.to_datetime(p["quarter"])
    p = p[p["q2"].gt(p["q1"])]
    if len(p) < 8:
        return None
    quarters = sorted(set(p["q1"]) | set(p["q2"]))
    if len(quarters) < 2:
        return None
    base = quarters[0]
    cols = {q: i for i, q in enumerate(quarters[1:])}
    x = np.zeros((len(p), len(quarters) - 1), dtype=float)
    for row, (_, r) in enumerate(p.iterrows()):
        if r["q2"] in cols:
            x[row, cols[r["q2"]]] += 1
        if r["q1"] in cols:
            x[row, cols[r["q1"]]] -= 1
    y = p["log_ret"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    dof = max(len(y) - x.shape[1], 1)
    sigma2 = float(resid @ resid / dof)
    try:
        cov = sigma2 * np.linalg.pinv(x.T @ x)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.zeros(len(beta))
    idx = np.exp(np.r_[0.0, beta])
    idx_lo = np.exp(np.r_[0.0, beta - 1.96 * se])
    idx_hi = np.exp(np.r_[0.0, beta + 1.96 * se])
    out = pd.DataFrame(
        {
            "quarter": quarters,
            "index": idx,
            "low": np.minimum(idx_lo, idx),
            "high": np.maximum(idx_hi, idx),
        }
    )
    return {"index": out, "pairs": len(p), "base": base}


def momentum_table(
    locality_year: pd.DataFrame, min_sales: int = 10, today: date | None = None
) -> tuple[pd.DataFrame, int | None]:
    """Town-level year-over-year price and volume change, using the latest complete year."""
    ly = locality_year.copy()
    if ly.empty:
        return pd.DataFrame(), None
    years = sorted(ly["year"].dropna().astype(int).unique())
    latest = years[-1]
    sales = ly.groupby("year")["clean_sales"].sum()
    complete = latest
    if latest >= (today or date.today()).year or (
        latest - 1 in sales.index and sales[latest] < 0.8 * sales[latest - 1]
    ):
        complete = latest - 1
    if complete - 1 not in years:
        return pd.DataFrame(), complete
    a = ly[ly["year"].eq(complete)].set_index("settlement_code")
    b = ly[ly["year"].eq(complete - 1)].set_index("settlement_code")
    both = a.join(b, lsuffix="_now", rsuffix="_prev", how="inner")
    both = both[
        both["clean_sales_now"].ge(min_sales)
        & both["clean_sales_prev"].ge(min_sales)
        & both["median_ppm_nis_now"].notna()
        & both["median_ppm_nis_prev"].gt(0)
    ].copy()
    if both.empty:
        return pd.DataFrame(), complete
    both["price_change_pct"] = (both["median_ppm_nis_now"] / both["median_ppm_nis_prev"] - 1) * 100
    both["volume_change_pct"] = (both["clean_sales_now"] / both["clean_sales_prev"] - 1) * 100
    both["town"] = both["name_now"].fillna(pd.Series(both.index.astype(str), index=both.index))
    out = both[
        [
            "town",
            "clean_sales_now",
            "clean_sales_prev",
            "median_ppm_nis_now",
            "price_change_pct",
            "volume_change_pct",
        ]
    ].reset_index(drop=True)
    return out.sort_values("price_change_pct", ascending=False), complete


_HOUSE_NUMBER = re.compile(r"\s+\d+[א-ת]?(?:\s*[-/]\s*\d+)?\s*$")


def primary_street(address: object) -> str | None:
    """First street name in an address string, without house number."""
    if pd.isna(address):
        return None
    part = str(address).split(";")[0].strip()
    part = _HOUSE_NUMBER.sub("", part).strip()
    part = re.sub(r"\s+", " ", part)
    return part or None


def street_premiums(
    deals: pd.DataFrame, town: str, months: int = 36, min_deals: int = 8
) -> pd.DataFrame:
    """Street-level median ₪/m² and premium to the town median (recent deals with an address)."""
    d = deals[deals["settlement"].astype(str).eq(str(town))].copy()
    if d.empty:
        return pd.DataFrame()
    latest = d["date"].max()
    d = d[d["date"].ge(latest - pd.DateOffset(months=months))]
    d["ppm"] = pd.to_numeric(d["ppm"], errors="coerce")
    d["street"] = d["addresses"].map(primary_street)
    town_med = d["ppm"].median()  # whole town, not only the deals that carry a street
    d = d.dropna(subset=["street", "ppm"])
    if d.empty or pd.isna(town_med) or town_med <= 0:
        return pd.DataFrame()
    g = (
        d.groupby("street")
        .agg(
            deals=("ppm", "size"), median_ppm=("ppm", "median"), median_amount=("amount", "median")
        )
        .reset_index()
    )
    g = g[g["deals"] >= min_deals].copy()
    if g.empty:
        return pd.DataFrame()
    g["premium_pct"] = (g["median_ppm"] / town_med - 1) * 100
    return g.sort_values("premium_pct", ascending=False).reset_index(drop=True)


def purchase_tax(price: float, brackets: list[tuple[float, float]] | None = None) -> float:
    """Progressive purchase tax on a single home; thresholds are editable in the UI."""
    if not np.isfinite(price) or price <= 0:
        return 0.0
    brackets = brackets or PURCHASE_TAX_BRACKETS
    tax, lower = 0.0, 0.0
    for upper, rate in brackets:
        if price <= lower:
            break
        taxable = min(price, upper) - lower
        tax += max(taxable, 0) * rate
        lower = upper
        if price <= upper:
            break
    return float(tax)


def mortgage_schedule(loan: float, annual_rate_pct: float, years: int) -> dict:
    """Monthly payment and annual interest/principal/balance summary."""
    years = max(int(years), 1)
    months = years * 12
    if loan <= 0:
        return {
            "payment": 0.0,
            "schedule": pd.DataFrame(
                {"year": range(1, years + 1), "interest": 0.0, "principal": 0.0, "balance": 0.0}
            ),
        }
    r = float(annual_rate_pct) / 100 / 12
    payment = loan * r / (1 - (1 + r) ** (-months)) if r else loan / months
    balance = loan
    rows = []
    for year in range(1, years + 1):
        interest = principal = 0.0
        for _ in range(12):
            i = balance * r
            p = min(payment - i, balance)
            interest += i
            principal += p
            balance = max(balance - p, 0.0)
        rows.append(
            {"year": year, "interest": interest, "principal": principal, "balance": balance}
        )
    return {"payment": float(payment), "schedule": pd.DataFrame(rows)}


def irr(cashflows: list[float]) -> float | None:
    """Internal rate of return by bisection; None when there is no sign change."""
    flows = np.asarray(cashflows, dtype=float)
    if len(flows) < 2 or not (np.any(flows < 0) and np.any(flows > 0)):
        return None
    lo, hi = -0.999, 10.0
    f = lambda r: float(np.sum(flows / (1 + r) ** np.arange(len(flows))))  # noqa: E731
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def investment_scenario(
    price: float,
    monthly_rent: float,
    down_pct: float = 25.0,
    rate_pct: float = 4.5,
    term_years: int = 25,
    hold_years: int = 10,
    rent_growth_pct: float = 2.0,
    price_growth_pct: float = 2.0,
    vacancy_pct: float = 4.0,
    maintenance_pct: float = 8.0,
    management_pct: float = 6.0,
    fixed_costs: float = 0.0,
    purchase_tax_amount: float | None = None,
    closing_costs_pct: float = 2.0,
    selling_costs_pct: float = 2.0,
    alternative_return_pct: float = 4.0,
) -> dict:
    """Levered rental scenario with IRR, net yield, equity and a simple rent-vs-buy comparison."""
    price = float(price)
    monthly_rent = float(monthly_rent)
    down_pct = min(max(float(down_pct), 0.0), 100.0)
    down = price * down_pct / 100
    loan = max(price - down, 0.0)
    tax = purchase_tax(price) if purchase_tax_amount is None else float(purchase_tax_amount)
    closing = price * float(closing_costs_pct) / 100
    initial = down + tax + closing
    mortgage = mortgage_schedule(loan, rate_pct, term_years)
    schedule = mortgage["schedule"]
    hold = max(int(hold_years), 1)
    rows = []
    cf = [-initial]
    for year in range(1, hold + 1):
        rent_annual = monthly_rent * 12 * (1 + rent_growth_pct / 100) ** (year - 1)
        vacancy = rent_annual * vacancy_pct / 100
        opex = rent_annual * (maintenance_pct + management_pct) / 100
        noi = rent_annual - vacancy - opex - float(fixed_costs)
        interest = (
            float(schedule.loc[schedule["year"] == year, "interest"].iloc[0])
            if year <= len(schedule)
            else 0.0
        )
        principal = (
            float(schedule.loc[schedule["year"] == year, "principal"].iloc[0])
            if year <= len(schedule)
            else 0.0
        )
        debt_service = interest + principal
        levered = noi - debt_service if year <= term_years else noi
        cf.append(levered)
        rows.append(
            {
                "year": year,
                "rent": rent_annual,
                "noi": noi,
                "debt_service": debt_service if year <= term_years else 0.0,
                "cash_flow": levered,
                "balance": float(schedule.loc[schedule["year"] == year, "balance"].iloc[0])
                if year <= len(schedule)
                else 0.0,
            }
        )
    sale_price = price * (1 + price_growth_pct / 100) ** hold
    selling_cost = sale_price * selling_costs_pct / 100
    balance_end = (
        float(schedule.loc[schedule["year"] == hold, "balance"].iloc[0])
        if hold <= len(schedule)
        else 0.0
    )
    net_sale = sale_price - selling_cost - balance_end
    cf[-1] += net_sale
    flows = pd.DataFrame(rows)
    flows.loc[flows.index[-1], "cash_flow"] += net_sale
    flows["cumulative_cash_flow"] = flows["cash_flow"].cumsum()
    gross_yield = monthly_rent * 12 / price * 100 if price else np.nan
    year1 = flows.iloc[0]
    net_yield = year1["noi"] / price * 100 if price else np.nan
    cash_on_cash = year1["cash_flow"] / initial * 100 if initial else np.nan
    alt = alternative_return_pct / 100
    rent_wealth = initial * (1 + alt) ** hold
    for year in range(1, hold + 1):
        ownership_outflow = (
            flows.loc[flows["year"] == year, "debt_service"].sum()
            + flows.loc[flows["year"] == year, "rent"].sum()
            * (vacancy_pct + maintenance_pct + management_pct)
            / 100
            + fixed_costs
        )
        rent_cost = monthly_rent * 12 * (1 + rent_growth_pct / 100) ** (year - 1)
        saving = ownership_outflow - rent_cost
        rent_wealth += saving * (1 + alt) ** (hold - year)
    # Break-evens for year 1, mirroring nadlan2's analyst core: the rent
    # (or, at the same down-payment share, the price) where levered cash
    # flow is exactly zero. None when no such figure exists.
    debt_service_y1 = float(year1["debt_service"])
    keep = 1 - vacancy_pct / 100 - (maintenance_pct + management_pct) / 100
    break_even_rent = (
        (debt_service_y1 + float(fixed_costs)) / (12 * keep) if keep > 0 else None
    )
    pay_factor = float(mortgage["payment"]) / loan if loan > 0 else 0.0
    per_shekel = (1 - down_pct / 100) * pay_factor * 12
    break_even_price = float(year1["noi"]) / per_shekel if per_shekel > 0 and year1["noi"] > 0 else None
    distributions = float(sum(cf[1:]))  # operating cash flows plus net sale proceeds
    total_profit = float(sum(cf))  # net of the initial cash outlay
    buy_wealth = distributions  # terminal wealth when the initial cash bought the home
    return {
        "initial_cash": float(initial),
        "down_payment": float(down),
        "loan": float(loan),
        "purchase_tax": float(tax),
        "closing_costs": float(closing),
        "monthly_payment": float(mortgage["payment"]),
        "gross_yield_pct": float(gross_yield),
        "net_yield_pct": float(net_yield),
        "cash_on_cash_pct": float(cash_on_cash),
        "irr": irr(cf),
        "total_profit": total_profit,
        "total_distributions": distributions,
        "equity_multiple": float(distributions / initial) if initial else np.nan,
        "sale_price": float(sale_price),
        "net_sale_proceeds": float(net_sale),
        "hold_years": hold,
        "cashflows": flows,
        "buy_wealth": float(buy_wealth),
        "rent_wealth": float(rent_wealth),
        "rent_vs_buy_difference": float(buy_wealth - rent_wealth),
        "cap_rate_pct": float(net_yield),
        "monthly_cash_flow_year1": float(year1["cash_flow"] / 12),
        "break_even_rent_monthly": break_even_rent,
        "break_even_price": break_even_price,
    }


WATCHLIST_SESSION_KEY = "pro_watchlist_items"  # this visitor's session only
WATCHLIST_IMPORT_MAX_BYTES = 256 * 1024
WATCHLIST_MAX_ITEMS = 100


def watchlist_session_items(session) -> list[dict]:
    """This visitor's watchlist, from their own session state.

    The page used to keep one server file every visitor could see, change and
    delete. It now lives in the session; download/upload below is how a visitor
    keeps it between sessions. The file helpers further down remain only for
    the owner's offline `ops/watchlist_check.py`, which the page no longer
    reads or writes."""
    data = session.get(WATCHLIST_SESSION_KEY)
    if not isinstance(data, list):
        return []
    return [i for i in data if isinstance(i, dict)][:WATCHLIST_MAX_ITEMS]


def watchlist_session_save(session, items: list[dict]) -> None:
    session[WATCHLIST_SESSION_KEY] = [i for i in items if isinstance(i, dict)][:WATCHLIST_MAX_ITEMS]


def watchlist_parse_import(raw: bytes, towns: list[str]) -> list[dict] | None:
    """Read a watchlist JSON a visitor downloaded earlier; None if unusable.

    Only known towns survive, thresholds are clamped to the UI range, and the
    baseline is rebuilt from plain numbers/strings — an uploaded file is
    untrusted input, not a session restore."""
    if not raw or len(raw) > WATCHLIST_IMPORT_MAX_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    rows = data.get("items") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return None
    known = {str(t) for t in towns}
    items: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        town = str(row.get("town") or "")
        if town not in known or town in seen:
            continue
        seen.add(town)
        threshold = _finite_number(row.get("threshold_pct"))
        baseline = row.get("baseline") if isinstance(row.get("baseline"), dict) else {}
        items.append(
            {
                "town": town,
                "added": str(row.get("added") or "")[:32],
                "baseline": {
                    "latest_date": str(baseline.get("latest_date") or "")[:32],
                    "deals_12m": int(_finite_number(baseline.get("deals_12m")) or 0),
                    "median_ppm": _finite_number(baseline.get("median_ppm")),
                },
                "threshold_pct": min(50.0, max(0.5, threshold if threshold else 5.0)),
            }
        )
        if len(items) >= WATCHLIST_MAX_ITEMS:
            break
    return items


def watchlist_load(path: Path = WATCHLIST_PATH) -> list[dict]:
    """Owner's offline watchlist file (ops/watchlist_check.py); not used by the page."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data.get("items", []) if isinstance(data, dict) else []
    except (OSError, ValueError):
        return []


def _finite_number(value) -> float | None:
    """JSON-safe number: infinities and NaNs become null instead of non-standard literals."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_safe(value):
    """Recursively turn non-finite floats into None so the file stays strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _finite_number(value)
    return value


def watchlist_save(items: list[dict], path: Path = WATCHLIST_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(
        {"items": _json_safe(items)}, ensure_ascii=False, indent=2, allow_nan=False
    )
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def town_snapshot(deals: pd.DataFrame, town: str) -> dict:
    d = deals[deals["settlement"].astype(str).eq(str(town))]
    if d.empty:
        return {}
    latest = d["date"].max()
    recent = d[d["date"].ge(latest - pd.DateOffset(months=12))]
    prior = d[
        d["date"].ge(latest - pd.DateOffset(months=24))
        & d["date"].lt(latest - pd.DateOffset(months=12))
    ]
    return {
        "latest_date": latest.date().isoformat(),
        "deals_12m": int(len(recent)),
        "prior_deals_12m": int(len(prior)),
        "median_ppm": float(recent["ppm"].median()) if len(recent) else np.nan,
        "prior_median_ppm": float(prior["ppm"].median()) if len(prior) else np.nan,
        "change_pct": (
            (recent["ppm"].median() / prior["ppm"].median() - 1) * 100
            if len(recent) and len(prior) and prior["ppm"].median()
            else np.nan
        ),
    }


def watchlist_add(
    items: list[dict], deals: pd.DataFrame, town: str, threshold_pct: float = 5.0
) -> list[dict]:
    if any(str(i.get("town")) == str(town) for i in items):
        return items
    snap = town_snapshot(deals, town)
    if not snap:
        return items
    return items + [
        {
            "town": town,
            "added": datetime.now().date().isoformat(),
            "baseline": {
                "latest_date": snap["latest_date"],
                "deals_12m": snap["deals_12m"],
                "median_ppm": _finite_number(snap["median_ppm"]),
            },
            "threshold_pct": float(threshold_pct),
        }
    ]


def watchlist_evaluate(items: list[dict], deals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in items:
        town = item.get("town")
        snap = town_snapshot(deals, town or "")
        if not snap:
            continue
        base = item.get("baseline") or {}
        baseline_date = pd.Timestamp(base["latest_date"]) if base.get("latest_date") else None
        new_deals = 0
        if baseline_date is not None:
            d = deals[deals["settlement"].astype(str).eq(str(town))]
            new_deals = int(d["date"].gt(baseline_date).sum())
        threshold = float(item.get("threshold_pct", 5.0))
        reasons = []
        if new_deals > 0:
            reasons.append(f"{new_deals} new deals")
        if (
            pd.notna(snap["change_pct"])
            and abs(snap["change_pct"]) >= threshold
            and snap["deals_12m"] >= 10
        ):
            reasons.append(f"price {snap['change_pct']:+.1f}% vs prior 12m")
        rows.append(
            {
                "town": town,
                "added": item.get("added", ""),
                "latest_date": snap["latest_date"],
                "deals_12m": snap["deals_12m"],
                "median_ppm": snap["median_ppm"],
                "change_pct": snap["change_pct"],
                "new_deals": new_deals,
                "threshold_pct": threshold,
                "alert": bool(reasons),
                "alert_reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def _clean_quality(clean: pd.DataFrame) -> dict:
    """Quality facts for the cleaned resale-deal table the Pro tools actually use."""
    total = len(clean)

    def pct(mask: pd.Series) -> float:
        return float(mask.mean() * 100) if total else 0.0

    def numeric(col: str) -> pd.Series:
        if col not in clean:
            return pd.Series(np.nan, index=clean.index, dtype=float)
        return pd.to_numeric(clean[col], errors="coerce")

    def blank(col: str) -> pd.Series:
        if col not in clean:
            return pd.Series(True, index=clean.index)
        return clean[col].astype("string").fillna("").str.strip().eq("")

    first = clean["date"].min() if total and "date" in clean else None
    last = clean["date"].max() if total and "date" in clean else None
    return {
        "rows": int(total),
        "first_date": None
        if first is None or pd.isna(first)
        else pd.Timestamp(first).date().isoformat(),
        "last_date": None
        if last is None or pd.isna(last)
        else pd.Timestamp(last).date().isoformat(),
        "missing_rooms_pct": pct(numeric("rooms").isna() | numeric("rooms").le(0)),
        "missing_year_pct": pct(numeric("year_built").isna() | numeric("year_built").le(0)),
        "missing_address_pct": pct(blank("addresses")),
        "missing_gush_pct": pct(blank("gush") | blank("helka")),
    }


def data_quality(db_path: Path | None = None, clean: pd.DataFrame | None = None) -> dict:
    path = Path(db_path) if db_path else None
    if path is None:
        import db

        path = db.default_path()
    try:
        conn = sqlite3.connect(path)
        try:
            row = conn.execute(
                "SELECT COUNT(*), MIN(date), MAX(date), "
                "SUM(CASE WHEN rooms IS NULL OR rooms <= 0 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN year_built IS NULL OR year_built <= 0 THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN addresses IS NULL OR TRIM(addresses) = '' THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN gush IS NULL OR TRIM(gush) = '' THEN 1 ELSE 0 END) "
                "FROM deals"
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.OperationalError:
        row = (0, None, None, 0, 0, 0, 0)
    total = row[0] or 0
    pct = lambda v: (v / total * 100) if total else 0.0  # noqa: E731
    out = {
        "rows": total,
        "first_date": row[1],
        "last_date": row[2],
        "missing_rooms_pct": pct(row[3] or 0),
        "missing_year_pct": pct(row[4] or 0),
        "missing_address_pct": pct(row[5] or 0),
        "missing_gush_pct": pct(row[6] or 0),
        "archive_rows": total,
        "archive_first_date": row[1],
        "archive_last_date": row[2],
        "hedonic_n": _hedonic().get("n_deals"),
        "hedonic_r2": _hedonic().get("r2"),
    }
    if clean is not None:
        out.update(_clean_quality(clean))
        out["hedonic_n"] = _hedonic().get("n_deals")
        out["hedonic_r2"] = _hedonic().get("r2")
    return out


# =================================================================================================
# Streamlit UI
# =================================================================================================

import altair as alt  # noqa: E402
import db as nadlan_db  # noqa: E402
import deal_mix  # noqa: E402
import hoods_deals  # noqa: E402
import lookup as property_lookup  # noqa: E402
import pydeck as pdk  # noqa: E402
import sales_breakdown as sb  # noqa: E402
import streamlit as st  # noqa: E402
import ui  # noqa: E402
import surroundings as around  # noqa: E402
import urban  # noqa: E402


@st.cache_data(ttl=3600, show_spinner=False)
def _ui_deals() -> pd.DataFrame:
    return sb.base_deals(sb._stamp())


@st.cache_data(ttl=3600, show_spinner=False)
def _cpi() -> pd.DataFrame:
    return macro.load_cpi()


@st.cache_data(ttl=3600, show_spinner=False)
def _trust_table(stamp: str) -> pd.DataFrame:
    return quality.quality_table(_ui_deals())


@st.cache_data(ttl=3600, show_spinner=False)
def _fair_value(stamp: str) -> pd.DataFrame:
    return analytics.fair_value_table(_ui_deals())


def _trust_strip(deals: pd.DataFrame, town: str) -> None:
    """Compact trust badges: sample, freshness, missingness, grade."""
    t = quality.town_trust(deals, town)
    if t.get("status") != "ok":
        st.caption("No recent sales sample for this town.")
        return
    c1, c2, c3, c4, c5 = st.columns(5)
    plain = {"delta_color": "off", "delta_arrow": "off"}
    c1.metric("Sales, 12m", f"{t['n_12m']:,}", f"Trust: {t['grade']}", **plain)
    c2.metric(
        "Last deal",
        f"{pd.Timestamp(t['latest_date']):%b %Y}",
        f"{t['stale_days']}d old" if t["stale"] else "fresh",
        **plain,
    )
    c3.metric("Missing build year", pr.pct(t["missing_year_pct"], signed=False))
    c4.metric("Missing rooms", pr.pct(t["missing_rooms_pct"], signed=False))
    c5.metric("Outlier share", pr.pct(t["outlier_pct"], signed=False))
    if t.get("partial_quarter"):
        st.caption(
            "⚠ The latest quarter is partial (the archive ends before quarter end) — treat its point as provisional."
        )
    if t["outlier_pct"] > 5 or t["missing_year_pct"] > 25:
        st.caption(
            "Low-data warning: this sample has a high missing-year or outlier share; treat estimates as preliminary."
        )


@st.cache_data(ttl=3600, show_spinner=False)
def _history(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, encoding="utf-8")


@st.cache_data(ttl=3600, show_spinner=False)
def _dq() -> dict:
    return data_quality()


@st.cache_data(ttl=86400, show_spinner=False)
def _amenities() -> pd.DataFrame:
    return proximity.load()


@st.cache_data(ttl=86400, show_spinner=False)
def _hood_list(town: str) -> list[dict]:
    return proximity.neighbourhoods(town)


@st.cache_data(ttl=86400, show_spinner=False)
def _parcel_risk(gush: str, helka: str) -> dict:
    """Live parcel risk screen using over.org.il's public endpoints (best effort)."""
    parcels = property_lookup.by_parcel(gush, helka)
    if not parcels:
        return {"ok": False, "error": "No parcel found for that gush/helka."}
    found = parcels[0]
    point = found.get("point")
    out = {
        "ok": True,
        "town": found.get("town"),
        "gush": found.get("gush"),
        "helka": found.get("helka"),
        "addresses": found.get("addresses") or [],
        "shelters": None,
        "noise": None,
        "plans": None,
        "cases": None,
        "tenders": None,
    }
    if not point or point.get("lat") is None:
        out["error"] = "This parcel has no map point, so around-parcel checks are limited."
        return out
    with contextlib.suppress(property_lookup.AROUND_ERRORS):
        out["shelters"] = around.shelters(property_lookup.fetch, point)
    with contextlib.suppress(property_lookup.AROUND_ERRORS):
        out["noise"] = around.airport_noise(property_lookup.fetch, point)
    with contextlib.suppress(property_lookup.AROUND_ERRORS):
        out["plans"] = around.zoning(property_lookup.fetch, point)
    with contextlib.suppress(property_lookup.AROUND_ERRORS):
        out["cases"] = around.crime(
            property_lookup.fetch, found.get("stat_area") or {}, found.get("town_code") or ""
        )
    with contextlib.suppress(property_lookup.AROUND_ERRORS):
        out["tenders"] = property_lookup.tenders(gush, helka)
    return out


def _town_list(deals: pd.DataFrame) -> list[str]:
    counts = deals["settlement"].dropna().astype(str).value_counts()
    return [t for t in counts.index.tolist() if counts[t] >= 5]


NO_HOOD = "Whole town"
HOOD_KEY = "pro_val_hood"
HOOD_MAP_LAST = "pro_val_hood_map_last"
HOOD_TOWN = "pro_val_hood_town"


def _town_with_hoods(deals: pd.DataFrame, town: str) -> pd.DataFrame:
    """One town's sales, each with its neighbourhood (None when it cannot be placed)."""
    rows = deals[deals["settlement"].astype(str).eq(str(town))].copy()
    code = ""
    if "settlement_code" in rows and rows["settlement_code"].notna().any():
        code = str(rows["settlement_code"].dropna().astype(str).mode().iloc[0])
    rows["hood"] = hoods_deals.assign(rows, code, town)
    return rows


def _hood_map(town: str, counts: pd.Series, selected: str) -> pdk.Deck | None:
    feats = hoods_deals.outline_feature_collection(town)
    centre = hoods_deals.town_centre(town)
    if not feats["features"] or centre is None:
        return None
    for feat in feats["features"]:
        props = feat["properties"]
        n = int(counts.get(props["name"], 0))
        # Solid fills only: green = enough sales to value there, grey = too few.
        props["fill"] = [15, 122, 69, 255] if n >= MIN_COMP_SALES else [138, 138, 138, 255]
        props["sales"] = n
    layer = pdk.Layer(
        "GeoJsonLayer",
        feats,
        id="hoods",
        pickable=True,
        filled=True,
        stroked=True,
        get_fill_color="properties.fill",
        get_line_color=[255, 255, 255, 255],
        line_width_min_pixels=1,
        auto_highlight=True,
        highlight_color=[16, 36, 47, 255],
    )
    layers = [layer]
    chosen = [f for f in feats["features"] if f["properties"]["name"] == selected]
    if chosen:  # selected = thick dark ring, not a wash
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                {"type": "FeatureCollection", "features": chosen},
                id="hoods-selected",
                filled=False,
                stroked=True,
                get_line_color=[16, 36, 47, 255],
                line_width_min_pixels=4,
            )
        )
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(longitude=centre[0], latitude=centre[1], zoom=11.5),
        map_style=None,
        tooltip={"text": "{name}\n{sales} home sales in the last 36 months"},
    )


def _neighbourhood_picker(town: str, town_df: pd.DataFrame) -> str | None:
    """Map and dropdown for one neighbourhood. Clicking the map selects the neighbourhood."""
    if town_df.empty or "hood" not in town_df or town_df["hood"].isna().all():
        st.caption("This town has no neighbourhood outlines yet, so values are for the whole town.")
        return None
    latest = town_df["date"].max()
    recent = town_df[town_df["date"].ge(latest - pd.DateOffset(months=COMP_MONTHS))]
    counts = recent["hood"].dropna().value_counts()
    options = [NO_HOOD] + sorted(n for n, c in counts.items() if c >= MIN_COMP_SALES)
    if st.session_state.get(HOOD_TOWN) != town:
        st.session_state[HOOD_TOWN] = town
        st.session_state[HOOD_KEY] = NO_HOOD
        st.session_state[HOOD_MAP_LAST] = None
    if st.session_state.get(HOOD_KEY) not in options:
        st.session_state[HOOD_KEY] = NO_HOOD
    selected = st.session_state[HOOD_KEY]

    deck = _hood_map(town, counts, selected)
    if deck is not None:
        with st.expander("Pick the neighbourhood on a map"):
            state = st.pydeck_chart(
                deck,
                height=380,
                on_select="rerun",
                selection_mode="single-object",
                key=f"pro_val_map_{town}",
            )
            picked = hoods_deals.picked_name(state, "hoods")
            # Apply a click only once; otherwise the map would keep overriding the dropdown.
            if picked and picked in options and picked != st.session_state.get(HOOD_MAP_LAST):
                st.session_state[HOOD_MAP_LAST] = picked
                st.session_state[HOOD_KEY] = picked
            st.caption(
                "Click a neighbourhood on the map to value a home there. Green = enough home "
                "sales in the last 36 months to value there; grey = too few sales. "
                "The thick dark ring is the selected neighbourhood."
            )
    choice = st.selectbox(
        "Neighbourhood",
        options,
        key=HOOD_KEY, persist_state="session",
        format_func=lambda n: (
            n
            if n == NO_HOOD
            else f"{pr.neighbourhood_name(n, town)} ({int(counts.get(n, 0)):,} sales)"
        ),
    )
    return None if choice == NO_HOOD else choice


@st.cache_data(ttl=3600, show_spinner=False)
def _raw_town_sales(town: str, since_iso: str) -> pd.DataFrame:
    conn = sqlite3.connect(nadlan_db.default_path())
    try:
        return deal_mix.load_raw(conn, town, date.fromisoformat(since_iso))
    finally:
        conn.close()


def _deal_mix_panel(town: str, town_df: pd.DataFrame) -> None:
    if town_df.empty:
        st.caption("No sales recorded for this town.")
        return
    since = (town_df["date"].max() - pd.DateOffset(months=12)).date()
    table = deal_mix.mix_table(_raw_town_sales(town, since.isoformat()))
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Median sale ₪": st.column_config.NumberColumn(format="%,.0f"),
            "Median ₪/m²": st.column_config.NumberColumn(format="%,.0f"),
        },
    )
    st.caption(
        f"Tax Authority sales in {pr.town(town)} since {since:%d %b %Y}. Only homes priced in Pro feed "
        "the estimates. Medians mix very different properties: for orientation only."
    )


def _valuation_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    st.markdown(
        "An estimate and likely range from similar recent sales. "
        "It cannot see floor, condition, view or exact street."
    )
    c1, c2, c3, c4 = st.container(key="pair").columns([2.2, 1, 1, 1])
    town = c1.selectbox(
        "Town",
        towns,
        key="pro_val_town", persist_state="session",
        format_func=pr.town,
        index=towns.index("תל אביב -יפו") if "תל אביב -יפו" in towns else 0,
    )
    rooms = int(c2.selectbox("Rooms", ["1", "2", "3", "4", "5", "6"], index=3, key="pro_val_rooms", persist_state="session"))
    area = float(
        c3.number_input(
            "Area (m²)", min_value=20.0, max_value=400.0, value=90.0, step=5.0, format="%.0f", key="pro_val_area", persist_state="session"
        )
    )
    year_built = int(
        c4.number_input(
            "Built", min_value=1900, max_value=2030, value=2000, step=1, key="pro_val_year", persist_state="session"
        )
    )

    st.caption("The rooms, area and build year are example values. Change them to match the home.")
    town_df = _town_with_hoods(deals, town)
    hood = _neighbourhood_picker(town, town_df)
    res = valuation_comps(town_df, town, rooms, area, year_built, hood=hood)
    if res.get("status") != "ok":
        st.warning(
            "Not enough comparable sales for that profile here. Try another neighbourhood or town, "
            "more rooms or a wider area."
        )
        with st.expander("How reliable is this town's data?"):
            _trust_strip(deals, town)
            _deal_mix_panel(town, town_df)
        return
    low, high, mid = res["low"], res["high"], res["estimate"]
    at = 100 * (mid - low) / ((high - low) or 1)
    st.markdown(
        f"<div class='card estimate'><div class='where'>Estimated value</div>"
        f"<div class='price'>About {pr.money(mid)}</div>"
        f"<div class='what'>Likely range {pr.money(low)} to {pr.money(high)}</div>"
        f"<div class='range'><i style='left:{at:.0f}%'></i></div>"
        f"<div class='ends'><span>{pr.money(low)}</span><span>{pr.money(high)}</span></div>"
        f"<div class='facts'><span class='chip{' warn' if res['confidence'].lower() == 'low' else ''}'>"
        f"{res['confidence'].title()} confidence</span>"
        f"<span class='chip'>{pr.full_money(res['ppm'])} per m²</span>"
        f"<span class='chip'>{res['n']:,} comparable sales</span></div></div>",
        unsafe_allow_html=True,
    )
    spread = (res["high"] - res["low"]) / res["estimate"] if res["estimate"] else 0.0
    confidence = res["confidence"].title()
    reason = (
        f"{spread:.0%} spread between the 10th and 90th percentile"
        if res["estimate"]
        else "spread unavailable"
    )
    confidence_note = (
        "too wide for medium or high confidence"
        if confidence.lower() == "low"
        else (
            "too wide for high confidence"
            if confidence.lower() == "medium"
            else "within the high-confidence band"
        )
    )
    st.caption(
        "Range: 10th–90th percentile of adjusted comparable sales. "
        f"Confidence: {reason}, {confidence_note}."
        + (" Choosing a neighbourhood usually narrows it." if confidence.lower() == "low" and not hood else "")
    )
    comps = res["comps"].copy()
    table = pd.DataFrame(
        {
            "Date": [pr.day(v) for v in comps["date"]],
            "Address": comps["addresses"].fillna(""),
            "Area m²": comps["area_sqm"].round(0),
            "Rooms": comps["rooms"],
            "Built": comps["year_built"],
            "Sale ₪": comps["amount"].round(0),
            "Adjusted ₪": comps["adjusted"].round(0),
            "Time factor": comps["time_factor"].round(2),
        }
    )
    addr = st.text_input(
        "Building / address history (optional)",
        key="pro_val_address", persist_state="session",
        placeholder="Type part of a street or address, e.g. Dizengoff",
    )
    if addr.strip():
        hist = analytics.address_history(deals, town, addr)
        since = pd.Timestamp(deals["date"].min()).year
        if hist.empty:
            st.info(f"No declared sales match that address text in this town since {since}.")
        else:
            h_table = hist.copy()
            h_table["date"] = [pr.day(v) for v in h_table["date"]]
            h_table = h_table.rename(
                columns={
                    "date": "Date",
                    "addresses": "Address",
                    "area_sqm": "Area m²",
                    "rooms": "Rooms",
                    "year_built": "Built",
                    "amount": "Sale ₪",
                    "ppm": "₪/m²",
                }
            )
            st.markdown(f"#### Address history · {len(h_table)} sales")
            st.dataframe(h_table, hide_index=True, width="stretch", height=220)
            st.caption(
                f"Sales since {since} whose address contains that text. Dates are the declared sale dates."
            )
    st.markdown("#### Most comparable sales")
    ui.phone_rows(
        "comps",
        [
            (
                str(c["Address"]).split(",")[0] or "Address not recorded",
                pr.full_money(c["Sale ₪"]),
                f"{c['Date']}, {c['Rooms']:g} rooms, {c['Area m²']:.0f} m²",
                f"adjusted {pr.full_money(c['Adjusted ₪'])}",
            )
            for _, c in table.head(12).iterrows()
        ],
    )
    st.container(key="desk_comps").dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Sale ₪": st.column_config.NumberColumn(format="%,.0f"),
            "Adjusted ₪": st.column_config.NumberColumn(format="%,.0f"),
            "Time factor": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    with st.expander("How reliable is this town's data?"):
        _trust_strip(deals, town)
        _deal_mix_panel(town, town_df)
    st.download_button(
        "Download comparable sales (CSV)",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"comps_{town}.csv".replace(" ", "_"),
        mime="text/csv",
        key="pro_comps_csv",
    )

    with st.expander("Accuracy and method, for professionals"):
        if st.button("Run accuracy check on the last 12 months", key="pro_bt_btn"):
            with st.spinner("Valuing recent sales from earlier comparable sales…"):
                st.session_state["pro_bt"] = (town, valuation_backtest(deals, town, max_sample=60))
        bt = st.session_state.get("pro_bt")
        if bt and bt[0] == town:
            b = bt[1]
            if b.get("n"):
                st.markdown("#### Accuracy check")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Test sales", f"{b['n']:,}")
                b2.metric("Median abs. error", pr.pct(b["median_abs_pct"] * 100, signed=False))
                b3.metric("Within ±10%", pr.pct(b["within_10_pct"] * 100, signed=False))
                b4.metric("Range covered actual", pr.pct(b["interval_coverage"] * 100, signed=False))
                st.caption(
                    "Each recent sale, valued using only earlier sales. "
                    f"{pr.pct(b['within_20_pct'] * 100, signed=False)} were within ±20%."
                )
            else:
                st.info("Not enough recent sales to run an accuracy check for this town.")

        deal_year = int(pd.Timestamp(deals["date"].max()).year)
        prem = analytics.town_premium_from_hedonic(_hedonic(), town)
        prem_label = "hedonic town premium"
        if prem is None:
            prem = analytics.raw_town_premium(deals, town) or 0.0
            prem_label = "recent premium vs national median"
        drv = analytics.driver_decomposition(
            _hedonic(), area, rooms, year_built, deal_year=deal_year, town_premium_pct=prem
        )
        st.markdown("#### What drives the estimate")
        ddf = pd.DataFrame(drv["factors"])
        shown = pd.DataFrame(
            {"Factor": ddf["factor"], "Effect": ddf["effect_pct"].map(lambda v: f"{v:+.1f}%")}
        )
        st.dataframe(shown, hide_index=True, width="stretch")
        st.caption(
            f"Reference flat: {drv['reference']['area']:.0f} m², {drv['reference']['rooms']:.0f} rooms, built {drv['reference']['year_built']}; "
            f"town premium = {prem:+.1f}% ({prem_label}). Total vs reference: {drv['total_premium_pct']:+.1f}%. "
            "Hedonic associations, not causes."
        )
        fv = _fair_value(sb._stamp())
        if not fv.empty:
            row_fv = fv[fv["town"].astype(str).eq(str(town))]
            if not row_fv.empty:
                r = row_fv.iloc[0]
                f1, f2, f3 = st.columns(3)
                f1.metric("Fair-value gap", pr.pct(r["gap_pct"]))
                f2.metric("Town median ₪/m²", pr.full_money(r["median_ppm"]))
                f3.metric("Comparable-town expected", pr.full_money(r["expected_ppm"]))
                st.caption(
                    "Characteristics-adjusted cross-town comparison (area, rooms, age, new-build share). "
                    "Positive means expensive relative to towns with similar housing stock."
                )


def _indices_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    st.markdown(
        "**Momentum and repeat-sales index.** Quarterly medians show the market level; the "
        "repeat-sales index follows the same homes over time."
    )
    town = st.selectbox(
        "Town",
        towns,
        key="pro_idx_town", persist_state="session",
        format_func=pr.town,
        index=towns.index("תל אביב -יפו") if "תל אביב -יפו" in towns else 0,
    )
    _trust_strip(deals, town)
    q = quarterly_stats(deals, town)
    mom = town_momentum(deals, town)
    if not mom or mom.get("median_ppm") is None:
        st.info("Not enough recent sales for momentum in this town.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Median ₪/m², last 12m", pr.full_money(mom.get("median_ppm")))
        m2.metric("Change vs prior 12m", pr.pct(mom.get("change_pct")))
        m3.metric(
            "Sales, last 12m",
            f"{mom.get('recent_n', 0):,}",
            pr.pct(mom.get("volume_change_pct")) + " vs prior",
        )
    cpi = _cpi()
    c1, c2 = st.columns(2)
    show_real = c1.checkbox(
        "Real terms (CPI-adjusted ₪)", value=False, key="pro_idx_real", persist_state="session", disabled=cpi.empty
    )
    seasonal_on = c2.checkbox(
        "Seasonally adjust quarterly medians", value=False, key="pro_idx_seasonal", persist_state="session"
    )
    if not q.empty:
        qp = q.copy()
        if seasonal_on:
            qp = analytics.seasonal_adjust(qp, date_col="quarter", value_col="median_ppm")
            qp["median_ppm"] = qp["seasonal_value"]
            qp["low"] = qp["low"] / qp["seasonal_factor"]
            qp["high"] = qp["high"] / qp["seasonal_factor"]
            qp["rolling_4q"] = qp["median_ppm"].rolling(4, min_periods=1).median()
        base_cpi = None
        if show_real and not cpi.empty:
            qp = macro.attach_cpi(qp, cpi, date_col="quarter")
            base_cpi = macro.cpi_at(cpi, cpi["date"].max())
            fac = float(base_cpi) / pd.to_numeric(qp["cpi"], errors="coerce")
            for col in ("median_ppm", "low", "high", "rolling_4q"):
                qp[col] = qp[col] * fac
        y_title = "Real ₪ per m²" if show_real else "₪ per m²"
        base = alt.Chart(qp).encode(x=alt.X("quarter:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")))
        band = base.mark_area(opacity=1, color="#dcebf2").encode(  # solid pale band
            y=alt.Y("low:Q", title=y_title), y2="high:Q"
        )
        line = base.mark_line(point=True, color="#0f6b8f").encode(
            y=alt.Y("median_ppm:Q", title=y_title),
            tooltip=[
                alt.Tooltip("quarter:T"),
                alt.Tooltip("median_ppm:Q", format=",.0f", title="Median ₪/m²"),
                alt.Tooltip("deals:Q", title="Deals"),
            ],
        )
        roll = base.mark_line(strokeDash=[5, 3], color="#d95f4b").encode(y=alt.Y("rolling_4q:Q"))
        st.altair_chart(alt.layer(band, line, roll).properties(height=300), width="stretch")
        extra = ""
        if show_real and base_cpi is not None:
            extra = f" Deflated to constant ₪ of {cpi['date'].max():%b %Y} using the CBS CPI."
        if seasonal_on:
            extra += " Seasonal factors remove the average calendar-quarter effect."
        if quality.partial_quarter(deals):
            extra += " The newest point is a partial quarter."
        st.caption(
            "Area: approximate 95% band of the quarterly median. Dashed line: four-quarter median."
            + extra
        )
    idx = repeat_sales_index(deals, town)
    if idx is None:
        st.info("Not enough same-address repeat sales in this town yet for a repeat-sales index.")
    else:
        st.markdown(f"#### Repeat-sales index · {idx['pairs']:,} matched pairs")
        base_q = f"{idx['base'].year} Q{(idx['base'].month - 1) // 3 + 1}"
        chart = (
            alt.Chart(idx["index"])
            .mark_line(point=True, color="#0f6b8f")
            .encode(
                x=alt.X("quarter:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                y=alt.Y("index:Q", title=f"Index, {base_q} = 1", scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip("quarter:T"),
                    alt.Tooltip("index:Q", format=".3f"),
                    alt.Tooltip("low:Q", format=".3f"),
                    alt.Tooltip("high:Q", format=".3f"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Same settlement, address, area, rooms and build year; pairs at least 60 days apart. Approximate 95% band."
        )

    mix = analytics.mix_adjusted_index(deals, town)
    if mix is None:
        st.info("Not enough sales for a mix-adjusted index in this town yet.")
    else:
        st.markdown("#### Mix-adjusted index (hedonic quarter effects)")
        mix_chart = (
            alt.Chart(mix["index"])
            .mark_line(point=True, color="#e0a84f")
            .encode(
                x=alt.X("quarter:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                y=alt.Y(
                    "index:Q",
                    title=f"Index, {mix['base']:%Y} Q{(mix['base'].month - 1) // 3 + 1} = 1",
                    scale=alt.Scale(zero=False),
                ),
                tooltip=[
                    alt.Tooltip("quarter:T"),
                    alt.Tooltip("index:Q", format=".3f"),
                    alt.Tooltip("low:Q", format=".3f"),
                    alt.Tooltip("high:Q", format=".3f"),
                    alt.Tooltip("deals:Q"),
                ],
            )
            .properties(height=240)
        )
        st.altair_chart(mix_chart, width="stretch")
        st.caption(
            f"Controls for log area, rooms, building age and new/planned status; {mix['n']:,} sales, R² {mix['r2']:.2f}. "
            "The quarter coefficients isolate price movement from a changing mix of flats; approximate 95% band."
        )

    st.markdown("#### Transaction activity (supply-side proxy)")
    ast = quality.activity_stats(deals, town)
    if ast:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric(
            "Sales, 12m", f"{ast['deals_12m']:,}", pr.pct(ast["volume_change_pct"]) + " vs prior"
        )
        a2.metric("Avg sales / quarter", f"{ast['avg_deals_per_quarter']:.1f}")
        a3.metric("New-build share", pr.pct(ast["new_share_pct"], signed=False))
        a4.metric("Prior 12m sales", f"{ast['deals_prior_12m']:,}")
        act = quality.activity_summary(deals, town)
        if not act.empty:
            st.altair_chart(
                alt.Chart(act)
                .mark_bar(color="#0f6b8f")
                .encode(
                    x=alt.X("quarter:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
                    y=alt.Y("deals:Q", title="Deals"),
                    tooltip=[
                        alt.Tooltip("quarter:T"),
                        alt.Tooltip("deals:Q"),
                        alt.Tooltip("new_share_pct:Q", format=".1f"),
                    ],
                )
                .properties(height=180),
                width="stretch",
            )
        st.caption(
            ast["proxy_note"] + " New vs resale is inferred from build year, not an explicit flag."
        )

    st.markdown("#### Normalized comparison basket")
    pick = st.multiselect(
        "Towns (rebased to 100 at each town's first usable quarter)",
        towns,
        default=[town],
        key="pro_basket_towns", persist_state="session",
        format_func=pr.town,
    )[:6]
    if len(pick) >= 2:
        basket = analytics.comparison_basket(deals, pick)
        if basket.empty:
            st.info("Not enough quarterly sales for these towns yet.")
        else:
            st.line_chart(basket, height=260)
            st.caption(
                "Median ₪/m² per quarter, each town rebased to 100 at its first quarter with at least 5 sales."
            )
    else:
        st.caption("Pick two or more towns to compare their rebased price paths.")

    st.markdown("#### Town momentum table")
    ly = _history("locality_year.csv")
    mt, complete = momentum_table(ly)
    if mt.empty:
        st.info("No complete-year momentum table is available yet.")
    else:
        st.caption(
            f"Latest complete year in the archive: {complete}. Towns need at least 10 clean sales "
            "in both years. Price change is the median ₪/m² change."
        )
        shown = mt.copy()
        shown.insert(0, "Town", shown["town"].map(pr.town))
        shown = shown.drop(columns=["town"]).rename(
            columns={
                "clean_sales_now": f"Sales {complete}",
                "clean_sales_prev": f"Sales {complete - 1}",
                "median_ppm_nis_now": "Median ₪/m²",
                "price_change_pct": "Price change %",
                "volume_change_pct": "Volume change %",
            }
        )
        st.dataframe(shown, hide_index=True, width="stretch", height=360)
        st.download_button(
            "Download town momentum (CSV)",
            shown.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"town_momentum_{complete}.csv",
            mime="text/csv",
            key="pro_momentum_csv",
        )


def _investment_tab() -> None:
    st.markdown(
        "**Investment scenario.** Cash flow and IRR, with a sale at the end. Purchase tax uses the 2025 "
        "single-home brackets; edit the field if your case differs. Not tax or investment advice."
    )
    c1, c2, c3 = st.columns(3)
    price = float(
        c1.number_input(
            "Purchase price (₪)",
            min_value=100_000.0,
            max_value=100_000_000.0,
            value=2_500_000.0,
            step=50_000.0,
            key="pro_inv_price", persist_state="session",
        )
    )
    rent = float(
        c2.number_input(
            "Monthly rent (₪)",
            min_value=0.0,
            max_value=1_000_000.0,
            value=7_000.0,
            step=250.0,
            key="pro_inv_rent", persist_state="session",
        )
    )
    down = float(
        c3.number_input(
            "Down payment %",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
            step=1.0,
            key="pro_inv_down", persist_state="session",
        )
    )
    c4, c5, c6 = st.columns(3)
    rate = float(
        c4.number_input(
            "Mortgage rate %",
            min_value=0.0,
            max_value=20.0,
            value=4.5,
            step=0.1,
            key="pro_inv_rate", persist_state="session",
        )
    )
    term = int(
        c5.number_input(
            "Mortgage term (years)", min_value=1, max_value=40, value=25, step=1, key="pro_inv_term", persist_state="session"
        )
    )
    hold = int(
        c6.number_input(
            "Holding period (years)",
            min_value=1,
            max_value=40,
            value=10,
            step=1,
            key="pro_inv_hold", persist_state="session",
        )
    )
    with st.expander("Assumptions: growth, costs and exit"):
        a1, a2, a3 = st.columns(3)
        rent_g = float(
            a1.number_input(
                "Rent growth % / year",
                min_value=-20.0,
                max_value=30.0,
                value=2.0,
                step=0.5,
                key="pro_inv_rentg", persist_state="session",
            )
        )
        price_g = float(
            a2.number_input(
                "Price growth % / year",
                min_value=-30.0,
                max_value=30.0,
                value=2.0,
                step=0.5,
                key="pro_inv_priceg", persist_state="session",
            )
        )
        alt_ret = float(
            a3.number_input(
                "Alternative return % / year",
                min_value=0.0,
                max_value=30.0,
                value=4.0,
                step=0.5,
                key="pro_inv_alt", persist_state="session",
            )
        )
        b1, b2, b3 = st.columns(3)
        vac = float(
            b1.number_input(
                "Vacancy % of rent",
                min_value=0.0,
                max_value=50.0,
                value=4.0,
                step=0.5,
                key="pro_inv_vac", persist_state="session",
            )
        )
        maint = float(
            b2.number_input(
                "Maintenance % of rent",
                min_value=0.0,
                max_value=50.0,
                value=8.0,
                step=0.5,
                key="pro_inv_maint", persist_state="session",
            )
        )
        mgmt = float(
            b3.number_input(
                "Management % of rent",
                min_value=0.0,
                max_value=50.0,
                value=6.0,
                step=0.5,
                key="pro_inv_mgmt", persist_state="session",
            )
        )
        d1, d2, d3 = st.columns(3)
        fixed = float(
            d1.number_input(
                "Annual fixed costs (₪)",
                min_value=0.0,
                max_value=1_000_000.0,
                value=30_000.0,
                step=1_000.0,
                key="pro_inv_fixed", persist_state="session",
            )
        )
        over_tax = st.checkbox("Override purchase tax", key="pro_inv_overtax", persist_state="session")
        tax_value = float(purchase_tax(price))
        tax = (
            float(
                d2.number_input(
                    "Purchase tax (₪)",
                    min_value=0.0,
                    max_value=100_000_000.0,
                    value=tax_value
                    if not over_tax
                    else float(st.session_state.get("pro_inv_tax_value", tax_value)),
                    step=5_000.0,
                    key="pro_inv_tax_value", persist_state="session",
                    disabled=not over_tax,
                )
            )
            if over_tax
            else tax_value
        )
        buy_cost = float(
            d3.number_input(
                "Buying costs %",
                min_value=0.0,
                max_value=20.0,
                value=2.0,
                step=0.5,
                key="pro_inv_buycost", persist_state="session",
            )
        )
        e1, e2 = st.columns(2)
        sell_cost = float(
            e1.number_input(
                "Selling costs %",
                min_value=0.0,
                max_value=20.0,
                value=2.0,
                step=0.5,
                key="pro_inv_sellcost", persist_state="session",
            )
        )
        st.caption(
            f"Estimated purchase tax at current price: {pr.full_money(purchase_tax(price))}."
        )
        _ = e2
    res = investment_scenario(
        price,
        rent,
        down,
        rate,
        term,
        hold,
        rent_g,
        price_g,
        vac,
        maint,
        mgmt,
        fixed,
        tax,
        buy_cost,
        sell_cost,
        alt_ret,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Initial cash", pr.full_money(res["initial_cash"]))
    m2.metric("Monthly mortgage", pr.full_money(res["monthly_payment"]))
    m3.metric("Gross yield", pr.pct(res["gross_yield_pct"], signed=False))
    m4.metric("Net yield", pr.pct(res["net_yield_pct"], signed=False))
    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Cash-on-cash, year 1", pr.pct(res["cash_on_cash_pct"]))
    n2.metric(
        "IRR over hold", pr.pct((res["irr"] or 0) * 100) if res["irr"] is not None else pr.MISSING
    )
    n3.metric(
        "Equity multiple",
        pr.MISSING if not np.isfinite(res["equity_multiple"]) else f"{res['equity_multiple']:.2f}×",
    )
    n4.metric("Total profit", pr.full_money(res["total_profit"]))
    b1, b2, b3 = st.columns(3)
    b1.metric(
        "Break-even rent",
        pr.full_money(res["break_even_rent_monthly"]) + "/mo"
        if res["break_even_rent_monthly"] is not None
        else pr.MISSING,
    )
    b2.metric(
        "Break-even price",
        pr.full_money(res["break_even_price"])
        if res["break_even_price"] is not None
        else pr.MISSING,
    )
    b3.metric("Monthly cash flow, year 1", pr.full_money(res["monthly_cash_flow_year1"]))
    st.caption(
        "Break-evens are where year-1 levered cash flow is zero: rent at this price, "
        "or price at this rent and the same down-payment share."
    )
    flows = res["cashflows"].copy()
    chart = (
        alt.Chart(flows)
        .mark_bar(color="#0f6b8f")
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("cash_flow:Q", title="Cash flow ₪"),
            tooltip=[alt.Tooltip("year:O"), alt.Tooltip("cash_flow:Q", format=",.0f")],
        )
    )
    st.altair_chart(chart.properties(height=240), width="stretch")
    st.caption(
        f"Final year includes the projected sale: {pr.full_money(res['sale_price'])} gross, "
        f"{pr.full_money(res['net_sale_proceeds'])} after selling costs and remaining mortgage."
    )
    with st.expander("Annual cash-flow table"):
        st.dataframe(
            flows.rename(
                columns={
                    "year": "Year",
                    "rent": "Rent",
                    "noi": "NOI",
                    "debt_service": "Debt service",
                    "cash_flow": "Cash flow",
                    "balance": "Mortgage balance",
                }
            ).round(0),
            hide_index=True,
            width="stretch",
        )
    st.markdown("#### Price-growth sensitivity")
    rows = []
    for delta in (-10, -5, 0, 5, 10):
        s = investment_scenario(
            price,
            rent,
            down,
            rate,
            term,
            hold,
            rent_g,
            price_g + delta,
            vac,
            maint,
            mgmt,
            fixed,
            tax,
            buy_cost,
            sell_cost,
            alt_ret,
        )
        rows.append(
            {
                "Price growth": f"{price_g + delta:+.1f}%",
                "IRR": (s["irr"] or 0) * 100,
                "Total profit ₪": s["total_profit"],
            }
        )
    sens = pd.DataFrame(rows)
    st.dataframe(
        sens,
        hide_index=True,
        width="stretch",
        column_config={
            "IRR": st.column_config.NumberColumn(format="%.1f%%"),
            "Total profit ₪": st.column_config.NumberColumn(format="%,.0f"),
        },
    )
    st.markdown("#### Rent × rate sensitivity (cash-on-cash, year 1)")
    grid = []
    for rent_shift in (-20, -10, 0, 10, 20):
        row = {"Rent": f"{rent_shift:+d}%"}
        for rate_shift in (-2, -1, 0, 1, 2):
            s2 = investment_scenario(
                price,
                rent * (1 + rent_shift / 100),
                down,
                max(rate + rate_shift, 0),
                term,
                hold,
                rent_g,
                price_g,
                vac,
                maint,
                mgmt,
                fixed,
                tax,
                buy_cost,
                sell_cost,
                alt_ret,
            )
            row[f"Rate {rate_shift:+d}pp"] = s2["cash_on_cash_pct"]
        grid.append(row)
    st.dataframe(
        pd.DataFrame(grid),
        hide_index=True,
        width="stretch",
        column_config={
            c: st.column_config.NumberColumn(format="%.1f%%")
            for c in grid[0]
            if c != "Rent"
        },
    )
    st.caption("Same scenario, only rent (rows) and mortgage rate (columns) moved.")
    r1, r2, r3 = st.columns(3)
    r1.metric("Buy wealth after hold", pr.full_money(res["buy_wealth"]))
    r2.metric("Rent + invest wealth", pr.full_money(res["rent_wealth"]))
    r3.metric("Buy minus rent", pr.full_money(res["rent_vs_buy_difference"]))
    st.caption(
        "Assumes the down payment, costs and any yearly outflow above rent are invested at the "
        "alternative return. Ignores tax on investment gains."
    )


def _risk_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    st.markdown(
        "**Micro-location and risk.** Street premiums, nearby amenities, and a check of one gush/helka "
        "for shelters, airport noise, zoning, police cases and land tenders."
    )
    c1, c2 = st.columns([2, 1])
    town = c1.selectbox(
        "Town for street premiums",
        towns,
        key="pro_risk_town", persist_state="session",
        format_func=pr.town,
        index=towns.index("תל אביב -יפו") if "תל אביב -יפו" in towns else 0,
    )
    min_deals = int(c2.slider("Minimum street sales", 5, 30, 8, key="pro_risk_min", persist_state="session"))
    streets = street_premiums(deals, town, min_deals=min_deals)
    if streets.empty:
        st.info("No street has enough recent address-level sales for this threshold.")
    else:
        top = streets.head(12).copy()
        bottom = streets.tail(8).copy()
        for frame in (top, bottom):
            frame["Town premium"] = frame["premium_pct"].map(lambda v: f"{v:+.1f}%")
        shown = pd.concat([top, bottom]).drop_duplicates("street")
        shown = shown.rename(
            columns={
                "street": "Street",
                "deals": "Sales",
                "median_ppm": "Median ₪/m²",
                "median_amount": "Median sale ₪",
            }
        )
        st.dataframe(
            shown[["Street", "Sales", "Median ₪/m²", "Median sale ₪", "Town premium"]],
            hide_index=True,
            width="stretch",
            column_config={
                "Median ₪/m²": st.column_config.NumberColumn(format="%,.0f"),
                "Median sale ₪": st.column_config.NumberColumn(format="%,.0f"),
            },
        )
        st.caption(
            "Against the median of all recent sales in the town. A street with 8–10 sales can swing "
            "widely; treat it as a lead."
        )
    st.markdown("#### Neighbourhood amenities")
    hood_list = _hood_list(town)
    if not hood_list:
        st.info(
            "No neighbourhood polygon is available for this town, so amenity proximity is not shown."
        )
    else:
        hood_name = st.selectbox(
            "Neighbourhood",
            [h["name"] for h in hood_list],
            key="pro_risk_hood", persist_state="session",
            format_func=lambda n: pr.neighbourhood_name(n, town),
        )
        hood = next(h for h in hood_list if h["name"] == hood_name)
        amenities = _amenities()
        if amenities.empty:
            st.info("Amenity data isn't available right now.")
        else:
            near = proximity.summary(amenities, hood["lat"], hood["lon"])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Schools ≤ 1 km", near["school"]["count"])
            k2.metric("Kindergartens ≤ 800 m", near["kindergarten"]["count"])
            k3.metric("Parks ≤ 800 m", near["park"]["count"])
            k4.metric("Viewpoints ≤ 1.5 km", near["viewpoint"]["count"])
            nearest = []
            for cat in ("school", "kindergarten", "park", "viewpoint"):
                metres = near[cat]["nearest_m"]
                nearest.append(f"{cat} {metres:,.0f} m" if metres is not None else f"{cat} –")
            st.caption(
                "Nearest straight-line distances from the neighbourhood polygon's centre: "
                + ", ".join(nearest)
                + ". Not walking distance or an official school catchment. "
                "© OpenStreetMap contributors (ODbL)."
            )
    cities, _ = urban.load()
    hit = cities[cities["key"].eq(urban.normalize(town))]
    if not hit.empty:
        row = hit.iloc[0]
        st.markdown("#### Urban renewal context")
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Pipeline homes", pr.count(row.get("units_pipeline")))
        u2.metric("Projects", pr.count(row.get("projects_total")))
        u3.metric("With permits", pr.count(row.get("projects_with_permits")))
        u4.metric("Events, 90d", pr.count(row.get("events_90d")))
        st.caption("mitar.co.il / Urban Renewal Authority registry; not an official publication.")

    st.markdown("#### Parcel risk screen")
    g1, g2, g3 = st.columns([1, 1, 1])
    gush = g1.text_input("Gush", key="pro_risk_gush", persist_state="session", placeholder="e.g. 6639")
    helka = g2.text_input("Helka", key="pro_risk_helka", persist_state="session", placeholder="e.g. 12")
    if g3.button("Run parcel risk screen", key="pro_risk_btn"):
        if not gush.strip().isdigit() or not helka.strip().isdigit():
            st.warning("Enter numeric gush and helka.")
        else:
            with st.spinner("Checking over.org.il layers…"):
                try:
                    st.session_state["pro_risk_result"] = _parcel_risk(gush.strip(), helka.strip())
                except Exception as exc:  # network layer is best-effort
                    st.session_state["pro_risk_result"] = {"ok": False, "error": str(exc)}
    risk = st.session_state.get("pro_risk_result")
    if risk:
        if not risk.get("ok"):
            st.warning(risk.get("error") or "The parcel check did not return data.")
        else:
            st.markdown(
                f"**Parcel {risk.get('gush')}/{risk.get('helka')}**"
                + (f" · {pr.town(risk.get('town'))}" if risk.get("town") else "")
            )
            if risk.get("addresses"):
                st.caption("Addresses: " + ", ".join(risk["addresses"][:8]))
            if risk.get("error"):
                st.info(risk["error"])
            k1, k2, k3, k4, k5 = st.columns(5)
            shelters = risk.get("shelters")
            k1.metric("Shelters nearby", f"{len(shelters['items']) if shelters else 0}")
            noise = risk.get("noise")
            k2.metric("Airport noise", "Inside" if noise else "Outside")
            plans = risk.get("plans")
            k3.metric(
                "Zoning plans",
                f"{plans['Plan'].nunique()}"
                if isinstance(plans, pd.DataFrame) and not plans.empty
                else "0",
            )
            cases = risk.get("cases")
            latest_case = (cases or {}).get("years") or []
            k4.metric("Police cases latest", f"{latest_case[0]['total']:,}" if latest_case else "–")
            tenders = risk.get("tenders")
            k5.metric(
                "Land tenders", f"{len(tenders):,}" if isinstance(tenders, pd.DataFrame) else "0"
            )
            st.caption(
                "Police cases are open cases in the town or statistical area. "
                "Look up a property has the details of each layer."
            )


def _watchlist_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    items = watchlist_session_items(st.session_state)
    frame = watchlist_evaluate(items, deals) if items else pd.DataFrame()
    if not frame.empty and frame["alert"].any():
        alerts = frame[frame["alert"]]
        st.warning(
            "**Watchlist alerts:** "
            + "; ".join(f"{pr.town(r['town'])} — {r['alert_reason']}" for _, r in alerts.iterrows())
        )
    st.markdown(
        "**Watchlist.** Save towns and see new deals or price moves beyond your threshold. "
        "Your list stays in this browser session only — other visitors cannot see or "
        "change it. Download it below to keep it, and upload it next time to restore it."
    )
    c1, c2, c3 = st.columns([2, 1, 1])
    town = c1.selectbox("Town to watch", towns, key="pro_w_town", persist_state="session", format_func=pr.town)
    threshold = float(
        c2.number_input(
            "Alert threshold %", min_value=0.5, max_value=50.0, value=5.0, step=0.5, key="pro_w_thr", persist_state="session"
        )
    )
    if c3.button("Add to watchlist", key="pro_w_add"):
        updated = watchlist_add(items, deals, town, threshold)
        watchlist_session_save(st.session_state, updated)
        st.rerun()
    with st.expander("Restore a downloaded watchlist", expanded=False):
        uploaded = st.file_uploader(
            "Watchlist JSON you downloaded earlier",
            type=["json"],
            key="pro_w_upload",
            help="Replaces this session's list. Only towns on this site are kept.",
        )
        if uploaded is not None and st.session_state.get("pro_w_upload_seen") != uploaded.file_id:
            st.session_state["pro_w_upload_seen"] = uploaded.file_id
            restored = watchlist_parse_import(uploaded.getvalue(), towns)
            if restored is None:
                st.error("That file is not a watchlist this site can read.")
            else:
                watchlist_session_save(st.session_state, restored)
                st.rerun()
    if frame.empty:
        st.info("No towns on the watchlist yet.")
    else:
        shown = frame.copy()
        shown["Town"] = shown["town"].map(pr.town)
        shown["Median ₪/m²"] = shown["median_ppm"].map(lambda v: pr.full_money(v))
        shown["Change"] = shown["change_pct"].map(pr.pct)
        shown["Status"] = shown["alert"].map({True: "ALERT", False: "quiet"})
        shown = shown[
            [
                "Town",
                "latest_date",
                "deals_12m",
                "Median ₪/m²",
                "Change",
                "new_deals",
                "Status",
                "alert_reason",
            ]
        ].rename(
            columns={
                "latest_date": "Latest deal",
                "deals_12m": "Deals 12m",
                "new_deals": "New since baseline",
                "alert_reason": "Reason",
            }
        )
        st.dataframe(shown, hide_index=True, width="stretch")
        if frame["alert"].any():
            st.caption(
                "Reviewing a town resets its baseline to the latest deal date; existing alerts stay visible until then."
            )
        manage = st.selectbox(
            "Manage a watchlist town",
            frame["town"].tolist(),
            key="pro_w_manage", persist_state="session",
            format_func=pr.town,
        )
        m1, m2 = st.columns(2)
        if m1.button("Mark reviewed (reset baseline)", key="pro_w_review"):
            snap = town_snapshot(deals, manage)
            if snap:
                for item in items:
                    if str(item.get("town")) == str(manage):
                        item["baseline"] = {
                            "latest_date": snap["latest_date"],
                            "deals_12m": snap["deals_12m"],
                            "median_ppm": snap["median_ppm"],
                        }
                watchlist_session_save(st.session_state, items)
                st.rerun()
        if m2.button("Remove from watchlist", key="pro_w_remove"):
            watchlist_session_save(
                st.session_state, [i for i in items if str(i.get("town")) != str(manage)]
            )
            st.rerun()
        st.download_button(
            "Download watchlist (JSON)",
            json.dumps({"items": items}, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="watchlist.json",
            mime="application/json",
            key="pro_w_download",
        )


def _portfolio_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    st.markdown(
        "**Portfolio & credit.** Add properties to see value, leverage, yield, DSCR, concentration "
        "and a price/rate stress grid. Values are entered by you unless you copy an estimate from "
        "Valuation & comps. This is a screening tool, not a lending decision."
    )
    props = list(st.session_state.get("pro_portfolio", []))
    c1, c2, c3 = st.columns(3)
    town = c1.selectbox("Town", towns, key="pro_pf_town", persist_state="session", format_func=pr.town)
    value = float(
        c2.number_input(
            "Current value (₪)",
            min_value=100_000.0,
            max_value=100_000_000.0,
            value=2_500_000.0,
            step=50_000.0,
            key="pro_pf_value", persist_state="session",
        )
    )
    loan = float(
        c3.number_input(
            "Loan balance (₪)",
            min_value=0.0,
            max_value=100_000_000.0,
            value=1_500_000.0,
            step=50_000.0,
            key="pro_pf_loan", persist_state="session",
        )
    )
    c4, c5, c6, c7 = st.columns(4)
    rent = float(
        c4.number_input(
            "Monthly rent (₪)",
            min_value=0.0,
            max_value=1_000_000.0,
            value=7_000.0,
            step=250.0,
            key="pro_pf_rent", persist_state="session",
        )
    )
    opex = float(
        c5.number_input(
            "Annual opex (₪)",
            min_value=0.0,
            max_value=10_000_000.0,
            value=12_000.0,
            step=1_000.0,
            key="pro_pf_opex", persist_state="session",
        )
    )
    rate = float(
        c6.number_input(
            "Mortgage rate %", min_value=0.0, max_value=20.0, value=4.5, step=0.1, key="pro_pf_rate", persist_state="session"
        )
    )
    term = int(
        c7.number_input(
            "Term (years)", min_value=1, max_value=40, value=25, step=1, key="pro_pf_term", persist_state="session"
        )
    )
    if st.button("Add property to portfolio", key="pro_pf_add"):
        props.append(
            {
                "town": town,
                "value": value,
                "loan": loan,
                "monthly_rent": rent,
                "annual_opex": opex,
                "rate_pct": rate,
                "term_years": term,
            }
        )
        st.session_state["pro_portfolio"] = props
        st.rerun()
    if not props:
        st.info("No properties in the portfolio yet.")
        return
    m = portfolio.portfolio_metrics(props)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Portfolio value", pr.money(m["total_value"]))
    k2.metric("Equity", pr.money(m["total_equity"]))
    k3.metric("LTV", pr.pct(m["ltv_pct"], signed=False))
    k4.metric("Cap rate", pr.pct(m["cap_rate_pct"], signed=False))
    k5.metric("DSCR", f"{m['dscr']:.2f}" if pd.notna(m["dscr"]) else "–")
    k6.metric("Cash flow / yr", pr.money(m["cash_flow"]))
    rows = m["rows"].copy()
    rows["Town"] = rows["town"].map(pr.town)
    shown = rows[
        [
            "Town",
            "value",
            "loan",
            "equity",
            "ltv_pct",
            "gross_yield_pct",
            "cap_rate_pct",
            "dscr",
            "cash_flow",
        ]
    ].rename(
        columns={
            "value": "Value",
            "loan": "Loan",
            "equity": "Equity",
            "ltv_pct": "LTV %",
            "gross_yield_pct": "Gross yield %",
            "cap_rate_pct": "Cap rate %",
            "dscr": "DSCR",
            "cash_flow": "Cash flow / yr",
        }
    )
    st.dataframe(shown, hide_index=True, width="stretch")
    rm = st.selectbox(
        "Remove a property",
        list(range(len(props))),
        format_func=lambda i: f"{pr.town(props[i]['town'])} — {pr.full_money(props[i]['value'])}",
        key="pro_pf_remove", persist_state="session",
    )
    if st.button("Remove selected property", key="pro_pf_remove_btn"):
        props.pop(int(rm))
        st.session_state["pro_portfolio"] = props
        st.rerun()
    st.markdown("#### Concentration by town")
    bt = m["by_town"].copy()
    if not bt.empty:
        bt["Town"] = bt["town"].map(pr.town)
        bt = bt[["Town", "properties", "value", "loan", "value_share_pct"]].rename(
            columns={
                "properties": "Properties",
                "value": "Value",
                "loan": "Loan",
                "value_share_pct": "Value share %",
            }
        )
        st.dataframe(bt, hide_index=True, width="stretch")
        st.caption(
            f"Top-town share {m['top_town_share_pct']:.1f}%; HHI {m['hhi_town']:.2f} (1.0 = one town)."
        )
    st.markdown("#### Stress grid")
    stress = portfolio.portfolio_stress(props)
    st.dataframe(
        stress.rename(
            columns={
                "price_shock_pct": "Price shock %",
                "rate_shock_pct": "Rate shock pp",
                "total_value": "Value",
                "total_equity": "Equity",
                "ltv_pct": "LTV %",
                "dscr": "DSCR",
                "cash_flow": "Cash flow / yr",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Rate shocks reprice the loan payment at the new rate on the same balance and term. No defaults, refinancing or tax effects."
    )
    st.download_button(
        "Download portfolio (CSV)",
        shown.to_csv(index=False).encode("utf-8-sig"),
        file_name="portfolio.csv",
        mime="text/csv",
        key="pro_pf_csv",
    )


def _workspace() -> dict:
    """The visitor's own views and notes, or the one shared file when that is switched on."""
    if workspace.SHARED:
        return workspace.load_workspace()
    return st.session_state.get("pro_workspace") or workspace.empty_workspace()


def _keep_workspace(ws: dict) -> None:
    if workspace.SHARED:
        workspace.save_workspace(ws)
    else:
        st.session_state["pro_workspace"] = ws


def _workspace_tab(deals: pd.DataFrame, towns: list[str]) -> None:
    ws = _workspace()
    st.markdown(
        "**Saved views and notes.** Keep named town/threshold views and notes beside the analysis. "
        + (
            "The list is shared: every visitor can see and change it."
            if workspace.SHARED
            else "Only you can see them, and they last while this page is open. To keep them, "
            "download the file below and import it next time."
        )
    )
    st.markdown("#### Save a view")
    c1, c2, c3 = st.columns([2, 2, 1])
    name = c1.text_input("View name", key="pro_ws_name", persist_state="session", placeholder="e.g. TA 5% watch")
    town = c2.selectbox("Town", towns, key="pro_ws_town", persist_state="session", format_func=pr.town)
    threshold = float(
        c3.number_input(
            "Threshold %", min_value=0.5, max_value=50.0, value=5.0, step=0.5, key="pro_ws_thr", persist_state="session"
        )
    )
    if st.button("Save view", key="pro_ws_save"):
        try:
            ws = workspace.add_view(ws, name, {"town": town, "threshold": threshold})
            _keep_workspace(ws)
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))
    if ws["views"]:
        vdf = pd.DataFrame(
            [
                {
                    "Name": v["name"],
                    "Town": pr.town((v.get("payload") or {}).get("town", "")),
                    "Threshold %": (v.get("payload") or {}).get("threshold"),
                    "Created": v.get("created_at", ""),
                }
                for v in ws["views"]
            ]
        )
        st.dataframe(vdf, hide_index=True, width="stretch")
        vpick = st.selectbox(
            "Remove a saved view", [v["name"] for v in ws["views"]], key="pro_ws_vremove", persist_state="session"
        )
        if st.button("Remove saved view", key="pro_ws_vremove_btn"):
            _keep_workspace(workspace.remove_view(ws, vpick))
            st.rerun()
    else:
        st.info("No saved views yet.")

    st.markdown("#### Notes")
    n1, n2 = st.columns([1, 3])
    note_town = n1.selectbox("Town for note", towns, key="pro_ws_ntown", persist_state="session", format_func=pr.town)
    note_author = n2.text_input("Author (optional)", key="pro_ws_author", persist_state="session")
    text = st.text_area(
        "Note",
        key="pro_ws_text", persist_state="session",
        placeholder="e.g. Street premiums look thin; recheck after next refresh",
    )
    if st.button("Add note", key="pro_ws_note_btn"):
        try:
            ws = workspace.add_note(ws, note_town, text, note_author)
            _keep_workspace(ws)
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))
    if ws["notes"]:
        ndf = pd.DataFrame(ws["notes"])
        ndf["Town"] = ndf["town"].map(lambda v: pr.town(v) if v else "")
        ndf = ndf[["created_at", "Town", "author", "text"]].rename(
            columns={"created_at": "Created", "author": "Author", "text": "Note"}
        )
        st.dataframe(ndf, hide_index=True, width="stretch")
        idx = st.selectbox("Remove note #", list(range(len(ws["notes"]))), key="pro_ws_nremove", persist_state="session")
        if st.button("Remove note", key="pro_ws_nremove_btn"):
            _keep_workspace(workspace.remove_note(ws, int(idx)))
            st.rerun()
    else:
        st.info("No notes yet.")

    st.markdown("#### Export / import")
    st.download_button(
        "Download workspace (JSON)",
        workspace.export_bytes(ws),
        file_name="nadlan_workspace.json",
        mime="application/json",
        key="pro_ws_export",
    )
    up = st.file_uploader("Import workspace JSON", type=["json"], key="pro_ws_upload")
    if up is not None and st.button("Import uploaded workspace", key="pro_ws_import"):
        try:
            imported = workspace.import_bytes(up.getvalue())
            _keep_workspace(imported)
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))


def _data_tab(deals: pd.DataFrame) -> None:
    dq = {**_dq(), **_clean_quality(deals)}
    hed = _hedonic()
    st.markdown("**Data quality, method and downloads.** The checks behind the Pro tools.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Clean resale deals (2022+)", f"{dq.get('rows', 0):,}")
    m2.metric("Deals from", pr.day(dq.get("first_date")) if dq.get("first_date") else pr.MISSING)
    m3.metric("Deals through", pr.day(dq.get("last_date")) if dq.get("last_date") else pr.MISSING)
    m4.metric(
        "Hedonic R²",
        f"{float(hed.get('r2', 0)):.2f}" if hed.get("r2") not in (None, "") else pr.MISSING,
    )
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Missing rooms", pr.pct(dq.get("missing_rooms_pct", 0), signed=False))
    q2.metric("Missing build year", pr.pct(dq.get("missing_year_pct", 0), signed=False))
    q3.metric("Missing address", pr.pct(dq.get("missing_address_pct", 0), signed=False))
    q4.metric("Missing gush/helka", pr.pct(dq.get("missing_gush_pct", 0), signed=False))
    st.caption(
        "Cleaned resale deals: dwellings, full ownership, 15–500 m², ₪100k+, plausible ₪/m². "
        f"Before those filters: {dq.get('archive_rows', 0):,} rows from "
        f"{dq.get('archive_first_date', pr.MISSING)} to {dq.get('archive_last_date', pr.MISSING)}. "
        f"Hedonic model: {hed.get('n_deals', 0):,} deals, generated {hed.get('generated_at', pr.MISSING)}."
    )
    st.markdown("#### Town trust table")
    qt = _trust_table(sb._stamp())
    if qt.empty:
        st.info("No trust table available yet.")
    else:
        gpick = st.multiselect(
            "Filter by trust grade",
            list(quality.DEAL_GRADES),
            default=list(quality.DEAL_GRADES),
            key="pro_dq_grade", persist_state="session",
        )
        qshow = qt[qt["grade"].isin(gpick)].copy()
        qshow["Town"] = qshow["settlement"].map(pr.town)
        qshow["Median ₪/m²"] = qshow["median_ppm"].map(lambda v: pr.full_money(v))
        qshow = qshow[
            [
                "Town",
                "grade",
                "n_12m",
                "n_total",
                "latest_date",
                "stale",
                "missing_rooms_pct",
                "missing_year_pct",
                "outlier_pct",
                "partial_quarter",
            ]
        ].rename(
            columns={
                "grade": "Trust",
                "n_12m": "Sales 12m",
                "n_total": "Sales total",
                "latest_date": "Last deal",
                "stale": "Stale",
                "missing_rooms_pct": "Missing rooms %",
                "missing_year_pct": "Missing year %",
                "outlier_pct": "Outlier %",
                "partial_quarter": "Partial Q",
            }
        )
        st.dataframe(qshow, hide_index=True, width="stretch", height=300)
        st.download_button(
            "Download town trust table (CSV)",
            qshow.to_csv(index=False).encode("utf-8-sig"),
            file_name="town_trust.csv",
            mime="text/csv",
            key="pro_dq_trust_csv",
        )
        st.caption(
            "Grades: High = ≥100 sales in 12m with low missingness/outliers; Medium ≥30; Low ≥10; Insufficient <10. Stale = newest deal older than 90 days. Partial Q = newest quarter is incomplete."
        )

    st.markdown("#### Per-town audit")
    all_towns = sorted(deals["settlement"].dropna().astype(str).unique())
    if all_towns:
        audit_town = st.selectbox(
            "Town for audit", all_towns, key="pro_dq_audit", persist_state="session", format_func=pr.town
        )
        at = quality.town_trust(deals, audit_town)
        an_t = quality.town_anomalies(deals, audit_town)
        if at.get("status") == "ok":
            z1, z2, z3, z4 = st.columns(4)
            z1.metric("Trust grade", at["grade"])
            z2.metric("Sales 12m / total", f"{at['n_12m']:,} / {at['n_total']:,}")
            z3.metric("Last deal", at["latest_date"], f"{at['stale_days']}d old")
            z4.metric("Suspect duplicates", f"{an_t.get('suspect_duplicates', 0):,}")
            st.caption(
                f"Missing rooms {at['missing_rooms_pct']:.1f}%, build year {at['missing_year_pct']:.1f}%, "
                f"address {at['missing_address_pct']:.1f}%; outlier share {at['outlier_pct']:.1f}%. "
                + ("Latest quarter is partial." if at.get("partial_quarter") else "")
            )
    st.markdown("#### Anomalies and source lineage")
    an = quality.anomaly_summary(deals)
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Rows flagged: ₪/m² bounds", f"{an.get('ppm_out_of_bounds', 0):,}")
    w2.metric(
        "Non-positive amount/area",
        f"{(an.get('nonpositive_amount', 0) + an.get('nonpositive_area', 0)):,}",
    )
    w3.metric("Suspect duplicates", f"{an.get('suspect_duplicates', 0):,}")
    w4.metric("Partial latest quarter", "Yes" if an.get("partial_quarter") else "No")
    manifest = quality.manifest(deals, hed, cpi_rows=macro.cpi_rows())
    st.download_button(
        "Download dataset manifest (JSON)",
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="nadlan_manifest.json",
        mime="application/json",
        key="pro_dq_manifest",
    )
    st.markdown(
        """
- **Deals:** Israel Tax Authority transaction archive (data.nadlan.gov.il and over.org.il yearly exports); declared prices, cleaned to dwellings/full ownership, 15–500 m², ≥₪100k, ₪1k–₪250k/m².
- **CPI:** Central Bureau of Statistics consumer price index (series 120010), snapshot in `sources/cpi.json`, chained across base-year changes.
- **Hedonic model:** `build_hedonic.py` on the deals table; model card in `sources/hedonic.json`.
- **Boundaries/neighbourhoods:** OpenStreetMap and over.org.il, refreshed by the build scripts; see README.
- **Limitations:** no listings/DOM/asking prices/inventory/permits; no floor, condition or view.
        """
    )
    st.markdown("#### Downloads")
    loc = DATA / "localities.csv"
    if loc.exists():
        st.download_button(
            "Town long-run summary (CSV)",
            loc.read_bytes(),
            file_name="nadlan_localities.csv",
            mime="text/csv",
            key="pro_data_loc_csv",
        )
    if hed:
        st.download_button(
            "Hedonic model card (JSON)",
            json.dumps(hed, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="hedonic.json",
            mime="application/json",
            key="pro_data_hedonic_json",
        )
    st.markdown("#### Method and limitations")
    st.markdown(
        """
- **Valuation:** comparable sales from the last 36 months in the same town, adjusted for area
  (hedonic elasticity), rooms, age (capped at 60 years, as in the hedonic fit), new/planned status
  and the town's trailing quarterly ₪/m² trend. The range is the weighted 10th–90th percentile of
  adjusted comps. The accuracy check values each recent sale using strictly earlier sales (the
  previous day and earlier), never same-day sales. It does not see floor, condition, view,
  parking or exact street, so treat it as a screening estimate.
- **Repeat-sales index:** same settlement, address, area, rooms and build year, pairs at least
  60 days apart; log price change regressed on quarter dummies, with implausible annual returns
  (below −45% or above +55%) dropped. Approximate 95% bands.
- **Momentum:** latest complete year of the long-run archive, with at least 10 clean sales in
  both years. The current calendar year and years with under 80% of the prior year's volume are
  not treated as complete.
- **Investment:** levered cash-flow model with editable assumptions; IRR uses annual cash flows
  and a sale at the end. Total profit is net of the initial cash outlay; the equity multiple is
  total distributions divided by initial cash. Purchase-tax thresholds are 2025 single-home
  brackets and can be overridden.
- **Risk:** street premiums use recent address-level sales; the parcel screen queries over.org.il
  and its layer caveats, so it is only as current as those layers.
        """
    )


def render(part: str = "all") -> None:
    deals = _ui_deals()
    if deals is None or deals.empty:
        st.info("The resale deals are still being loaded. Please check back later.")
        return
    deals = deals.copy()
    towns = _town_list(deals)
    if part == "estimate":
        _valuation_tab(deals, towns)
        return
    if part == "tools":
        tools = {
            "Indices & momentum": lambda: _indices_tab(deals, towns),
            "Investment": _investment_tab,
            "Portfolio & credit": lambda: _portfolio_tab(deals, towns),
            "Risk & micro-location": lambda: _risk_tab(deals, towns),
            "Watchlist": lambda: _watchlist_tab(deals, towns),
            "Saved views & notes": lambda: _workspace_tab(deals, towns),
            "Trust & data": lambda: _data_tab(deals),
        }
        st.caption(
            "Decision tools built on the same declared sales. Statistical screening aids, not appraisals."
        )
        pick = st.selectbox("Tool", list(tools), key="pro_tool", persist_state="session")
        tools[pick]()
        return
    st.markdown(
        "## Pro analysis\n"
        "Decision tools built on the same declared-sale data as the rest of the site. "
        "Estimates are statistical screening aids, not appraisals."
    )
    t_val, t_idx, t_inv, t_port, t_risk, t_watch, t_ws, t_data = st.tabs(
        [
            "Valuation & comps",
            "Indices & momentum",
            "Investment",
            "Portfolio & credit",
            "Risk & micro-location",
            "Watchlist",
            "Saved views & notes",
            "Trust & data",
        ]
    )
    with t_val:
        _valuation_tab(deals, towns)
    with t_idx:
        _indices_tab(deals, towns)
    with t_inv:
        _investment_tab()
    with t_port:
        _portfolio_tab(deals, towns)
    with t_risk:
        _risk_tab(deals, towns)
    with t_watch:
        _watchlist_tab(deals, towns)
    with t_ws:
        _workspace_tab(deals, towns)
    with t_data:
        _data_tab(deals)
