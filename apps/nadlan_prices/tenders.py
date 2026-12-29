"""Israel Land Authority land tenders for one town, next to what homes there sell for.

Calls over.org.il's open API from this Streamlit server and caches each answer for a day:
- /api/michrazim/series  per year: lots, lots won, homes, median land cost per home
- /api/michrazim/lots    the lots themselves, newest first

Land tender prices are per lot. A lot can hold many homes, so the comparison with sales uses
the land cost per home (winning bid divided by the homes the lot allows), only for lots whose
bid is a total for the lot. Bidder and winner names are left out.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import geo
import hoods_deals
import lookup
import pandas as pd
import present as pr
import pydeck as pdk
import streamlit as st
from shapely.geometry import shape

DATA = Path(__file__).resolve().parent / "history_data"
LOT_COLUMNS = {
    "year": "Year",
    "tender_number": "Tender",
    "neighborhood": "Neighbourhood",
    "lot_name": "Lot",
    "purpose": "Use",
    "tender_type": "Tender type",
    "units": "Homes",
    "area_sqm": "Area m²",
    "threshold_price": "Reserve price ₪",
    "winning_amount": "Winning bid ₪",
    "amount_per_unit": "Bid per home ₪",
    "dev_costs_per_unit": "Development cost per home ₪",
    "bids": "Bids",
    "deadline": "Bids due",
    "status": "Status",
}


def series(town: str) -> pd.DataFrame:
    page = lookup.fetch(
        "/api/michrazim/series", (("settlement", town), ("amount_basis", "lot_total"))
    )
    frame = pd.DataFrame((page or {}).get("years") or [])
    if frame.empty:
        return frame
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    return frame.dropna(subset=["year"]).astype({"year": int}).sort_values("year")


def lots(town: str, limit: int = 200) -> pd.DataFrame:
    page = lookup.fetch(
        "/api/michrazim/lots", (("settlement", town), ("limit", limit), ("sort", "year_desc"))
    )
    return pd.DataFrame((page or {}).get("data") or [])


def home_prices(code: str) -> pd.DataFrame:
    path = DATA / "locality_year.csv"
    if not code or not path.exists():
        return pd.DataFrame(columns=["year", "median_price_nis"])
    frame = pd.read_csv(path, dtype={"settlement_code": str})
    frame = frame[frame["settlement_code"].eq(str(code)) & frame["reliable"].astype(bool)]
    return frame[["year", "median_price_nis"]]


def compare_frame(years: pd.DataFrame, homes: pd.DataFrame) -> pd.DataFrame:
    """Long form for one chart: land cost per home and median home price, by year."""
    parts = []
    if not years.empty and "median_land_cost_per_unit" in years:
        land = years[["year", "median_land_cost_per_unit"]].dropna()
        parts.append(
            land.rename(columns={"median_land_cost_per_unit": "nis"}).assign(
                series="Land per home (tender)"
            )
        )
    if not homes.empty:
        sold = homes.dropna().rename(columns={"median_price_nis": "nis"})
        parts.append(sold.assign(series="Median home sale"))
    if not parts:
        return pd.DataFrame(columns=["year", "nis", "series"])
    out = pd.concat(parts, ignore_index=True)
    return out[out["year"].ge(2000)]


TOWN_PICK_LAST = "td_town_pick_last"
HOOD_PICK_LAST = "td_hood_pick_last"


@st.cache_data(ttl=3600, show_spinner=False)
def _town_points() -> list[dict]:
    """One clickable marker per town, at a point inside its outline. Councils are left out."""
    doc = geo.load()
    points = []
    for feat in doc.get("features") or []:
        name = str((feat.get("properties") or {}).get("name") or "").strip()
        # Regional councils share this layer and overlap towns; a click should load a town.
        if not name or "מועצה" in name:
            continue
        spot = shape(feat["geometry"]).representative_point()
        points.append({"name": name, "lon": float(spot.x), "lat": float(spot.y)})
    return points


def _country_map() -> pdk.Deck:
    layer = pdk.Layer(
        "ScatterplotLayer",
        _town_points(),
        id="towns",
        pickable=True,
        get_position="[lon, lat]",
        get_fill_color=[15, 107, 143, 255],
        get_line_color=[255, 255, 255, 255],
        stroked=True,
        line_width_min_pixels=1,
        get_radius=1200,
        radius_min_pixels=3,
        radius_max_pixels=5,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 255],
    )
    return pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=31.55, longitude=34.95, zoom=7.0),
        map_style=None,
        tooltip={"text": "{name}"},
    )


def _hood_tender_map(town: str, counts: pd.Series, selected: str | None) -> pdk.Deck | None:
    feats = hoods_deals.outline_feature_collection(town)
    centre = hoods_deals.town_centre(town)
    if not feats["features"] or centre is None:
        return None
    for feat in feats["features"]:
        props = feat["properties"]
        n = int(counts.get(geo.hood_key(props["name"]), 0))
        # Solid fills only: green = has recent lots, grey = none.
        props["fill"] = [15, 122, 69, 255] if n else [138, 138, 138, 255]
        props["lots"] = n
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
        tooltip={"text": "{name}\n{lots} tender lots"},
    )


def render() -> None:
    st.markdown(
        "Land the state sold by tender in a town, by year, next to the median price of homes "
        "sold there. The tender price is per lot; the chart divides it by the homes the lot "
        "allows."
    )
    st.caption("Click a town on the map to load it, or type its name.")
    state = st.container(key="country_map_tenders").pydeck_chart(
        _country_map(),
        height=520,
        on_select="rerun",
        selection_mode="single-object",
        key="td_country_map",
    )
    picked_town = hoods_deals.picked_name(state, "towns")
    if picked_town and picked_town != st.session_state.get(TOWN_PICK_LAST):
        st.session_state[TOWN_PICK_LAST] = picked_town
        st.session_state["td_town"] = picked_town
        st.session_state.pop("td_hood", None)
    town = st.text_input(
        "Town (English or Hebrew)",
        "",
        key="td_town", persist_state="session",
        placeholder="באר שבע",
    )
    town = pr.hebrew_town(town.strip())
    if not town:
        return
    try:
        years = series(town.strip())
        recent = lots(town.strip())
    except RuntimeError:
        st.warning("over.org.il did not answer just now. Try again in a minute.")
        return
    if years.empty and recent.empty:
        st.info("No tenders found for that town name.")
        return
    town = town.strip()
    if st.session_state.get("td_hood_town") != town:
        st.session_state["td_hood_town"] = town
        st.session_state.pop("td_hood", None)
        st.session_state.pop(HOOD_PICK_LAST, None)
    hood = st.session_state.get("td_hood")
    if not recent.empty and "neighborhood" in recent:
        counts = recent["neighborhood"].dropna().astype(str).map(geo.hood_key).value_counts()
        deck = _hood_tender_map(town, counts, hood)
        if deck is not None:
            hstate = st.pydeck_chart(
                deck,
                height=520,
                on_select="rerun",
                selection_mode="single-object",
                key=f"td_hood_map_{town}",
            )
            picked_hood = hoods_deals.picked_name(hstate, "hoods")
            if picked_hood and picked_hood != st.session_state.get(HOOD_PICK_LAST):
                st.session_state[HOOD_PICK_LAST] = picked_hood
                st.session_state["td_hood"] = picked_hood
                hood = picked_hood
            st.caption(
                "Click a neighbourhood to show only its lots. Green = has recent lots; "
                "grey = no recent lots. The thick dark ring is the selected neighbourhood."
            )
    if hood:
        recent = recent[recent["neighborhood"].astype(str).map(geo.hood_key).eq(geo.hood_key(hood))]
        cols = st.columns([3, 1])
        cols[0].markdown(f"**Showing lots in {hood}**")
        if cols[1].button("Show the whole town", key="td_hood_clear"):
            st.session_state.pop("td_hood", None)
            st.session_state.pop(HOOD_PICK_LAST, None)
            st.rerun()
    code = ""
    if not recent.empty and "settlement_code" in recent:
        codes = recent["settlement_code"].dropna().astype(str)
        code = codes.mode().iloc[0] if not codes.empty else ""
    chart = compare_frame(years, home_prices(code))
    if not chart.empty:
        st.altair_chart(
            alt.Chart(chart)
            .mark_line(point=True)
            .encode(
                x=alt.X("year:O", title=None),
                y=alt.Y("nis:Q", title="₪", axis=alt.Axis(format=",.0f")),
                color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")),
                tooltip=["series", "year", alt.Tooltip("nis:Q", format=",.0f")],
            )
            .properties(height=320),
            width="stretch",
        )
    if not years.empty:
        show = years[
            [
                c
                for c in (
                    "year",
                    "lots",
                    "lots_won",
                    "lots_no_bids",
                    "units_won",
                    "median_land_cost_per_unit",
                    "median_bids",
                )
                if c in years
            ]
        ]
        st.dataframe(
            show.rename(
                columns={
                    "year": "Year",
                    "lots": "Lots offered",
                    "lots_won": "Lots sold",
                    "lots_no_bids": "No bids",
                    "units_won": "Homes sold",
                    "median_land_cost_per_unit": "Median land cost per home ₪",
                    "median_bids": "Median bids",
                }
            ).sort_values("Year", ascending=False),
            hide_index=True,
            width="stretch",
        )
    if not recent.empty:
        if "settlement" in recent:
            recent = recent.assign(settlement=[pr.town(t) for t in recent["settlement"]])
        open_now = recent[
            recent.get("status", pd.Series(dtype=str)).astype(str).str.contains("פתוח", na=False)
        ]
        if not open_now.empty:
            st.markdown(f"**Open for bids now:** {len(open_now):,} lots")
            cols = [c for c in LOT_COLUMNS if c in open_now]
            st.dataframe(
                open_now[cols].rename(columns=LOT_COLUMNS), hide_index=True, width="stretch"
            )
        st.markdown("**Latest lots**")
        cols = [c for c in LOT_COLUMNS if c in recent]
        st.dataframe(
            recent[cols].head(100).rename(columns=LOT_COLUMNS), hide_index=True, width="stretch"
        )
    st.caption(
        "Winning bids leave out development costs. Tenders priced per m² of flat (such as Mechir "
        "Lamishtaken) are not in the per-home figure. Source: Israel Land Authority via over.org.il; "
        "home sales from the Tax Authority."
    )
