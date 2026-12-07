"""TCO simulator: a petrol car against an electric car, over five years.

The interface is in Hebrew. The calculation lives in model.py.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from model import (
    DEFAULT_VEHICLES,
    ELECTRIC,
    PETROL,
    YEARS,
    Assumptions,
    blended_electricity_price,
    simulate,
    summarize,
)

DATA_DIR = Path(__file__).parent / "data"
FUEL_LABEL = {PETROL: "בנזין", ELECTRIC: "חשמלי"}
FUEL_COLOR = {PETROL: "#EF553B", ELECTRIC: "#636EFA"}

COLUMN_LABELS = {
    "model": "דגם",
    "fuel": "סוג",
    "year": "שנה",
    "unit_price": "מחיר אנרגיה יחידה (₪)",
    "rent": "שכירות שנתית",
    "energy": "אנרגיה שנתית",
    "travel_tax": "מס נסועה",
    "charger": "עמדה (שנה 1)",
    "tax_saving": "חיסכון מס/שווי שימוש",
    "salary_increase": "גידול נטו בשכר",
    "total": "עלות שנתית סה״כ",
}

st.set_page_config(page_title="סימולציית TCO - רכב חשמלי מול בנזין", layout="wide")
st.markdown(
    """
<style>
.main { direction: rtl; text-align: right; }
div[data-testid="stMetricValue"] { text-align: right; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_gas_prices() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "gas_prices.csv", parse_dates=["date"])
    return frame


def yearly_inputs(key: str, label: str, default: float, low: float, high: float, step: float):
    """One number input per year, 1 to 5."""
    return {
        year: st.number_input(
            f"שנה {year} - {label}",
            low,
            high,
            default,
            step=step,
            key=f"{key}_{year}",
        )
        for year in YEARS
    }


def sidebar_assumptions() -> tuple[Assumptions, int, dict[int, float], dict[int, float]]:
    """Read every sidebar input. Returns the assumptions, the home-charging share (%),
    the blended electricity price per year and the petrol price per year."""
    base = Assumptions()
    side = st.sidebar

    side.header("הגדרות סימולציה ⚙️")

    side.subheader("דמי חכירה (שכירות)")
    rent_petrol = side.number_input(
        "אחוז דמי חכירה בנזין (%)",
        0.01,
        0.10,
        base.rent_pct_petrol,
        step=0.001,
        format="%.3f",
    )
    rent_electric = side.number_input(
        "אחוז דמי חכירה חשמלי (%)",
        0.01,
        0.10,
        base.rent_pct_electric,
        step=0.001,
        format="%.3f",
    )

    side.subheader("נסועה 🚗")
    annual_km = side.number_input('נסועה שנתית (ק"מ)', 5_000, 60_000, int(base.annual_km), step=500)

    side.subheader("תמהיל טעינה חשמלית ⚡")
    home_pct = side.slider("אחוז טעינה ביתית (%)", 0, 100, 95, step=5)
    side.caption(f"טעינה ביתית: {home_pct}% | ציבורית: {100 - home_pct}%")

    side.subheader("תחזית מחירי אנרגיה ל-5 שנים 📊")
    with side.expander("מחירי בנזין לפי שנה (₪/ליטר)", expanded=False):
        fuel = yearly_inputs("fuel", "בנזין", 7.85, 4.0, 15.0, 0.1)
    with side.expander('מחירי טעינה ביתית לפי שנה (₪/קו"ט)', expanded=False):
        home_price = yearly_inputs("home_e", "חשמל ביתי", 0.6, 0.2, 2.0, 0.05)
    with side.expander('מחירי טעינה ציבורית לפי שנה (₪/קו"ט)', expanded=False):
        public_price = yearly_inputs("pub_e", "חשמל ציבורי", 2.5, 0.5, 5.0, 0.1)

    electricity = {
        year: blended_electricity_price(home_pct, home_price[year], public_price[year])
        for year in YEARS
    }

    side.subheader("מס נסועה (חוק ההסדרים) 📜")
    travel_tax_years = {
        year: side.toggle(f"שנה {year} - מס נסועה", value=(year >= 3)) for year in YEARS
    }

    side.subheader("הטבות ושכר 💼")
    salary_increase = side.number_input(
        "גידול בברוטו למשכורת (₪)", 0.0, 2_000.0, base.monthly_salary_increase
    )
    monthly_benefit = side.number_input(
        "הטבת שווי שימוש חודשית (₪)", 0.0, 3_000.0, base.monthly_benefit
    )

    assumptions = Assumptions(
        annual_km=annual_km,
        rent_pct_petrol=rent_petrol,
        rent_pct_electric=rent_electric,
        fuel_price=fuel,
        electricity_price=electricity,
        travel_tax_years=travel_tax_years,
        monthly_salary_increase=salary_increase,
        monthly_benefit=monthly_benefit,
    )
    return assumptions, home_pct, electricity, fuel


def render_tco_tab(a: Assumptions, electricity: dict, fuel: dict, home_pct: int) -> None:
    st.subheader("📋 הנחות יסוד למודל (שנה 1)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("נסועה שנתית", f'{a.annual_km:,.0f} ק"מ')
    c2.metric("מחיר בנזין (שנה 1)", f"₪{fuel[1]:.2f}")
    c3.metric(
        "מחיר חשמל משוקלל (שנה 1)",
        f'₪{electricity[1]:.2f} לקו"ט',
        help=f"ביתי {home_pct}% | ציבורי {100 - home_pct}%",
    )
    c4.metric("עמדת טעינה (שנה 1)", f"₪{a.charger_cost:,.0f}")

    st.markdown("---")

    yearly = simulate(DEFAULT_VEHICLES, a)
    totals = summarize(yearly)
    cheapest = totals.iloc[0]
    active_years = sum(a.travel_tax_years.values())

    st.subheader(f'ניתוח TCO ל-5 שנים (נסועה שנתית: {a.annual_km:,.0f} ק"מ)')
    c1, c2, c3 = st.columns(3)
    c1.metric("הדגם המשתלם ביותר (TCO)", cheapest["model"])
    c2.metric("עלות כוללת ל-5 שנים", f"₪{cheapest['total']:,.0f}")
    c3.metric("מס נסועה פעיל בשנים", f"{active_years} מתוך 5 שנים")

    st.markdown("---")

    bar = go.Figure(
        go.Bar(
            x=totals["model"],
            y=totals["total"],
            marker_color=[FUEL_COLOR[f] for f in totals["fuel"]],
            text=[f"₪{t:,.0f}" for t in totals["total"]],
            textposition="auto",
        )
    )
    bar.update_layout(
        xaxis_title=None,
        yaxis_title="עלות כוללת ל-5 שנים (₪)",
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
    )
    st.plotly_chart(bar, width="stretch")

    st.markdown("---")
    winner = cheapest["model"]
    st.subheader(f"מגמת עלות שנתית עבור הדגם המשתלם ביותר ({winner})")
    winner_rows = yearly[yearly["model"] == winner]
    line = go.Figure(
        go.Scatter(
            x=winner_rows["year"],
            y=winner_rows["total"],
            mode="lines+markers+text",
            text=[f"₪{t:,.0f}" for t in winner_rows["total"]],
            textposition="top center",
        )
    )
    line.update_layout(
        xaxis={"tickmode": "linear", "tick0": 1, "dtick": 1, "title": "שנה"},
        yaxis_title="עלות שנתית (₪)",
    )
    st.plotly_chart(line, width="stretch")

    st.markdown("---")
    st.subheader("טבלת סיכום עלות כוללת (TCO) - 5 שנים")
    summary_view = totals.rename(columns={"model": "דגם", "fuel": "סוג", "total": "סה״כ"})
    summary_view["סוג"] = summary_view["סוג"].map(FUEL_LABEL)
    st.dataframe(
        summary_view.style.format({"סה״כ": "₪{:,.0f}"}),
        width="stretch",
        hide_index=True,
    )

    with st.expander("טבלה מלאה - כל דגם לפי שנה"):
        full = yearly.rename(columns=COLUMN_LABELS)
        full["סוג"] = full["סוג"].map(FUEL_LABEL)
        st.dataframe(full, width="stretch", hide_index=True)

    st.info("המודל משכלל אוטומטית תמהיל טעינה ומחירי דלק/חשמל משתנים לכל אחת מ-5 השנים.")


def render_gas_tab() -> None:
    prices = load_gas_prices()
    st.subheader("מעקב מחירי בנזין (2024 - 2026)")
    st.markdown("טבלה המרכזת את עדכוני מחירי הדלק החודשיים וההיסטוריים:")

    view = prices.rename(columns={"date": "תאריך", "price_ils_per_litre": "מחיר לליטר (₪)"})
    st.dataframe(view, width="stretch", hide_index=True)

    fig = go.Figure(
        go.Scatter(
            x=prices["date"],
            y=prices["price_ils_per_litre"],
            mode="lines+markers",
            name="מחיר בנזין",
            line={"color": "#EF553B", "width": 2},
        )
    )
    fig.update_layout(
        title="מגמת מחירי בנזין לאורך זמן",
        xaxis_title="תאריך עדכון",
        yaxis_title="מחיר לליטר (₪)",
    )
    st.plotly_chart(fig, width="stretch")


sim_tab, gas_tab = st.tabs(["⚡ סימולציית TCO", "⛽ היסטוריית מחירי בנזין"])

with gas_tab:
    render_gas_tab()

with sim_tab:
    assumptions, home_pct, electricity, fuel = sidebar_assumptions()
    render_tco_tab(assumptions, electricity, fuel, home_pct)
