"""Portfolio and credit analytics for the Pro analysis tab.

Pure pandas/numpy functions over a list of property dicts. Each property may carry:
town, value (or price), loan, monthly_rent (or annual_rent), annual_opex, rate_pct, term_years.
No Streamlit here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_RATE = 4.5
DEFAULT_TERM = 25


def monthly_payment(loan: float, annual_rate_pct: float, years: int) -> float:
    loan = float(loan or 0.0)
    years = max(int(years or DEFAULT_TERM), 1)
    if loan <= 0:
        return 0.0
    r = float(annual_rate_pct or 0.0) / 100 / 12
    n = years * 12
    return float(loan * r / (1 - (1 + r) ** (-n))) if r else float(loan / n)


def _num(prop: dict, *keys, default: float = 0.0) -> float:
    for k in keys:
        if k in prop and prop[k] is not None and not pd.isna(prop[k]):
            return float(prop[k])
    return float(default)


def property_metrics(
    prop: dict,
    price_shock_pct: float = 0.0,
    rate_shock_pct: float = 0.0,
) -> dict:
    value = _num(prop, "value", "price")
    loan = _num(prop, "loan")
    monthly_rent = _num(prop, "monthly_rent")
    annual_rent = _num(prop, "annual_rent", default=monthly_rent * 12)
    annual_opex = _num(prop, "annual_opex")
    rate = _num(prop, "rate_pct", default=DEFAULT_RATE) + float(rate_shock_pct)
    term = int(_num(prop, "term_years", default=DEFAULT_TERM)) or DEFAULT_TERM
    stressed_value = value * (1 + float(price_shock_pct) / 100.0)
    debt_service = monthly_payment(loan, rate, term) * 12
    noi = annual_rent - annual_opex
    equity = stressed_value - loan
    return {
        "town": prop.get("town", ""),
        "value": stressed_value,
        "loan": loan,
        "equity": equity,
        "annual_rent": annual_rent,
        "noi": noi,
        "debt_service": debt_service,
        "cash_flow": noi - debt_service,
        "ltv_pct": (loan / stressed_value * 100) if stressed_value > 0 else np.nan,
        "gross_yield_pct": (annual_rent / stressed_value * 100) if stressed_value > 0 else np.nan,
        "cap_rate_pct": (noi / stressed_value * 100) if stressed_value > 0 else np.nan,
        "dscr": (noi / debt_service) if debt_service > 0 else np.nan,
        "cash_on_cash_pct": ((noi - debt_service) / equity * 100) if equity > 0 else np.nan,
        "rate_pct": rate,
    }


def portfolio_metrics(
    properties: list[dict],
    price_shock_pct: float = 0.0,
    rate_shock_pct: float = 0.0,
) -> dict:
    rows = [property_metrics(p, price_shock_pct, rate_shock_pct) for p in properties]
    df = pd.DataFrame(rows)
    if df.empty:
        return {
            "rows": df,
            "by_town": pd.DataFrame(),
            "n": 0,
            "total_value": 0.0,
            "total_loan": 0.0,
            "total_equity": 0.0,
            "ltv_pct": np.nan,
            "gross_yield_pct": np.nan,
            "cap_rate_pct": np.nan,
            "dscr": np.nan,
            "cash_flow": 0.0,
            "hhi_town": np.nan,
            "top_town_share_pct": np.nan,
        }
    total_value = float(df["value"].sum())
    total_loan = float(df["loan"].sum())
    total_rent = float(df["annual_rent"].sum())
    total_noi = float(df["noi"].sum())
    total_ds = float(df["debt_service"].sum())
    by_town = (
        df.groupby("town", dropna=False)
        .agg(
            properties=("value", "size"),
            value=("value", "sum"),
            loan=("loan", "sum"),
            noi=("noi", "sum"),
        )
        .reset_index()
    )
    by_town["value_share_pct"] = by_town["value"] / total_value * 100 if total_value else np.nan
    shares = (by_town["value"] / total_value).to_numpy(float) if total_value else np.array([])
    return {
        "rows": df,
        "by_town": by_town.sort_values("value", ascending=False).reset_index(drop=True),
        "n": int(len(df)),
        "total_value": total_value,
        "total_loan": total_loan,
        "total_equity": total_value - total_loan,
        "total_rent": total_rent,
        "total_noi": total_noi,
        "total_debt_service": total_ds,
        "cash_flow": total_noi - total_ds,
        "ltv_pct": (total_loan / total_value * 100) if total_value > 0 else np.nan,
        "gross_yield_pct": (total_rent / total_value * 100) if total_value > 0 else np.nan,
        "cap_rate_pct": (total_noi / total_value * 100) if total_value > 0 else np.nan,
        "dscr": (total_noi / total_ds) if total_ds > 0 else np.nan,
        "hhi_town": float((shares**2).sum()) if len(shares) else np.nan,
        "top_town_share_pct": float(shares.max() * 100) if len(shares) else np.nan,
    }


def portfolio_stress(
    properties: list[dict],
    price_shocks: tuple[float, ...] = (-20, -10, 0, 10),
    rate_shocks: tuple[float, ...] = (0, 1, 2),
) -> pd.DataFrame:
    """Grid of price and mortgage-rate shocks: value, LTV, DSCR and cash flow."""
    rows = []
    for ps in price_shocks:
        for rs in rate_shocks:
            m = portfolio_metrics(properties, price_shock_pct=ps, rate_shock_pct=rs)
            rows.append(
                {
                    "price_shock_pct": float(ps),
                    "rate_shock_pct": float(rs),
                    "total_value": m["total_value"],
                    "total_equity": m["total_equity"],
                    "ltv_pct": m["ltv_pct"],
                    "dscr": m["dscr"],
                    "cash_flow": m["cash_flow"],
                }
            )
    return pd.DataFrame(rows)


def concentration(properties: list[dict]) -> pd.DataFrame:
    m = portfolio_metrics(properties)
    return m["by_town"]
