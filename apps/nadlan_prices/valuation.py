"""Statistical price estimate fitted on Tax Authority deal records.

Coefficients come from sources/valuation.json, a copy of shared/valuation.json.
``estimate`` is plain maths; ``render`` is the Streamlit section.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import present as pr
import streamlit as st

FILE = Path(__file__).resolve().parent / "sources" / "valuation.json"


def load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8"))


def estimate(model: dict, code: int, size: float, rooms: float, built: int) -> dict | None:
    """{mid, low, high, basis, district} in ILS, or None from bad input.

    Towns with their own effect (78) use it; smaller towns fall back to
    their district effect, labelled basis="district".
    """
    town = next((t for t in model["towns"] if t["code"] == code), None)
    if town is None or not (20 <= size <= 400 and 1 <= rooms <= 10 and 1900 <= built <= 2030):
        return None
    effect, basis = town.get("effect"), "town"
    if effect is None:
        district = next((d for d in model.get("districts", []) if d["en"] == town.get("district")), None)
        if district is None:
            return None
        effect, basis = district["effect"], "district"
    c = model["coefficients"]
    age = (model["reference_year"] - min(built, model["reference_year"])) / 10
    mid = math.exp(
        c["intercept"]
        + c["ln_size"] * math.log(size)
        + c["rooms"] * rooms
        + c["age_decade"] * age
        + c.get("year_trend", 0) * (model["reference_year"] - 2025)
        + effect
    )
    spread = math.exp(model["range_log_half_width"])
    return {"mid": mid, "low": mid / spread, "high": mid * spread,
            "basis": basis, "district": town.get("district")}


def render() -> None:
    model = load()
    fit = model["fit"]
    towns = {t["code"]: t for t in sorted(model["towns"], key=lambda t: t["en"])}
    st.markdown(
        "### Statistical estimate from recorded deals\n"
        "A statistical estimate from recorded deals, not an appraisal. "
        "It does not know the street, floor or condition.\n\n"
        "<p class='he-under' lang='he' dir='rtl'>אומדן סטטיסטי מעסקאות שנרשמו, לא שמאות. "
        "הוא לא יודע מה הרחוב, הקומה או מצב הדירה.</p>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    code = c1.selectbox(
        "Town · יישוב",
        list(towns),
        index=list(towns).index(5000),
        format_func=lambda k: f"{towns[k]['en']} · {towns[k]['he']}",
        key="val_town",
    )
    size = c2.number_input("Size, m² · גודל", min_value=20, max_value=400, value=80, step=5, key="val_size")
    rooms = c3.number_input("Rooms · חדרים", min_value=1.0, max_value=10.0, value=3.0, step=0.5, key="val_rooms")
    built = c4.number_input("Year built · שנת בנייה", min_value=1900, max_value=2030, value=2000, step=1, key="val_built")
    got = estimate(model, code, size, rooms, built)
    if got:
        st.markdown(
            f"<div class='card estimate'><div class='where'>Estimate · אומדן</div>"
            f"<div class='price'>About {pr.money(got['mid'])}</div>"
            f"<div class='what'>Likely range {pr.money(got['low'])} to {pr.money(got['high'])}"
            f"{' · district-level estimate for this smaller town' if got['basis'] == 'district' else ''}</div></div>",
            unsafe_allow_html=True,
        )
    st.caption(
        f"Fitted on {fit['n']:,} deals ({fit['towns']} towns with their own effect, "
        f"district fallback for smaller towns), {fit['from']} to {fit['to']}. "
        f"R² {fit['r2']}; on held-out sales the typical (median) miss was "
        f"{fit['holdout_median_abs_pct_error']}%. Source: {fit['source']}."
    )
