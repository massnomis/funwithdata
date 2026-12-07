"""Tel Aviv real-estate deals on a heatmap, from the nadlan.gov.il deal records.

Enter a neighbourhood ID in the sidebar and press "Fetch and map".

Run with:  streamlit run app.py
"""

from __future__ import annotations

import folium
import pandas as pd
import streamlit as st
from folium.plugins import HeatMap
from geo import attach_coordinates, locate_street, make_geocoder
from nadlan import NadlanError, fetch_deals, parse_deals
from streamlit_folium import st_folium

CITY = "Tel Aviv"
DEFAULT_CENTRE = (32.0853, 34.7818)
DEFAULT_NEIGHBOURHOOD = "65210050"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_deals(neighborhood_id: str) -> pd.DataFrame:
    return parse_deals(fetch_deals(neighborhood_id))


@st.cache_resource
def geocoder():
    return make_geocoder()


# Failed lookups are cached too, for a day, so a street that cannot be placed
# is not retried on every rerun.
@st.cache_data(ttl=24 * 3600, show_spinner=False)
def coordinates(street: str) -> tuple[float, float] | None:
    return locate_street(street, CITY, geocoder())


st.set_page_config(page_title="Tel Aviv real-estate heatmap", layout="wide")
st.title("📍 Tel Aviv real-estate heatmap")

st.sidebar.header("Source")
neighborhood_input = st.sidebar.text_input(
    "Neighbourhood ID",
    value=DEFAULT_NEIGHBOURHOOD,
    help="The neighbourhood ID used by nadlan.gov.il.",
)
if st.sidebar.button("Fetch and map", type="primary"):
    st.session_state["neighborhood"] = neighborhood_input.strip()

neighborhood = st.session_state.get("neighborhood")
if not neighborhood:
    st.info("Enter a neighbourhood ID in the sidebar and press **Fetch and map**.")
    st.stop()

try:
    with st.spinner("Fetching deals from nadlan.gov.il…"):
        deals = load_deals(neighborhood)
except NadlanError as exc:
    st.error(str(exc))
    st.stop()

if deals.empty:
    st.warning("No deals found for this ID.")
    st.stop()

streets = sorted(deals["street"].unique())
progress = st.progress(0.0, text="Locating streets…")
located_streets: dict[str, tuple[float, float] | None] = {}
for i, street in enumerate(streets, start=1):
    located_streets[street] = coordinates(street)
    progress.progress(i / len(streets), text=f"Locating streets… {i}/{len(streets)}")
progress.empty()

mapped = attach_coordinates(deals, located_streets)
col_deals, col_streets, col_mapped = st.columns(3)
col_deals.metric("Deals", f"{len(deals):,}")
col_streets.metric("Streets", f"{len(streets):,}")
col_mapped.metric("Deals on the map", f"{len(mapped):,}")

if mapped.empty:
    st.warning("None of the streets could be placed on the map.")
else:
    centre = (mapped["lat"].mean(), mapped["lon"].mean())
    fmap = folium.Map(location=centre, zoom_start=14)
    heat = [[r.lat, r.lon, r.price / 1_000_000] for r in mapped.itertuples()]
    HeatMap(heat, radius=20, blur=15).add_to(fmap)
    # returned_objects=[] stops map panning from rerunning the whole page.
    st_folium(fmap, height=600, returned_objects=[])

st.subheader("Deals")
st.dataframe(
    deals,
    hide_index=True,
    width="stretch",
    column_config={
        "street": "Street",
        "price": st.column_config.NumberColumn("Price (₪)", format="₪%d"),
        "date": st.column_config.DatetimeColumn("Date", format="DD/MM/YYYY"),
    },
)
if not mapped.empty and len(mapped) < len(deals):
    st.caption(
        f"{len(deals) - len(mapped):,} deals are not on the map: their street was not found."
    )
