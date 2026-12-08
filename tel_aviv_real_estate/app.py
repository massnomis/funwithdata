"""Tel Aviv–Yafo real-estate deals on a heatmap, from the Tax Authority's open data.

Data: the "nadlan" dataset on odata.org.il (Creative Commons Attribution). Deals are
placed by street, because the records carry no house number.

Run with:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import deals
import folium
import pandas as pd
import streamlit as st
from deals import DealsError
from folium.plugins import HeatMap
from streamlit_folium import st_folium

STREETS_FILE = Path(__file__).resolve().parent / "data" / "street_coordinates.csv"
DEFAULT_CENTRE = (32.0853, 34.7818)


@st.cache_data(ttl=24 * 3600, show_spinner="Loading deals from odata.org.il…")
def load_deals() -> pd.DataFrame:
    return deals.parse_deals(deals.fetch_city_deals())


@st.cache_data(show_spinner=False)
def load_streets() -> pd.DataFrame | None:
    if not STREETS_FILE.exists():
        return None
    table = pd.read_csv(STREETS_FILE)
    return table.dropna(subset=["lat", "lon"]).reset_index(drop=True)


st.set_page_config(
    page_title="Tel Aviv real-estate deals", page_icon=":material/home:", layout="wide"
)
st.title("Tel Aviv–Yafo real-estate deals")
st.caption(
    "Recorded sales from the Israel Tax Authority, by street. Source: odata.org.il "
    "(nadlan dataset, Creative Commons Attribution)."
)

try:
    all_deals = load_deals()
except DealsError as exc:
    st.error(str(exc))
    st.stop()

if all_deals.empty:
    st.warning("The open-data service returned no deals for Tel Aviv–Yafo.")
    st.stop()

streets = load_streets()
if streets is None:
    st.error(
        "The street coordinates file is missing. Run `python scripts/geocode_streets.py` "
        "to build data/street_coordinates.csv."
    )
    st.stop()
placed = {
    street: (lat, lon)
    for street, lat, lon in zip(streets["street"], streets["lat"], streets["lon"], strict=True)
}

# ------------------------------------------------------------------ filters
first_year = int(all_deals["date"].dt.year.min())
last_year = int(all_deals["date"].dt.year.max())
kinds_all = sorted(all_deals["kind"].unique())

with st.sidebar:
    st.header("Filters")
    years = st.slider("Sale year", first_year, last_year, (2015, last_year))
    homes_only = st.toggle(
        "Homes only", value=True, help="Apartments, detached and two-family houses."
    )
    kinds = (
        sorted(deals.HOME_KINDS & set(kinds_all))
        if homes_only
        else st.multiselect("Kind of property", kinds_all, default=kinds_all)
    )
    price_max = int(all_deals["price"].quantile(0.99) // 100_000 * 100_000)
    max_price = st.slider(
        "Price up to (₪ millions)",
        0.0,
        round(price_max / 1_000_000, 1),
        round(price_max / 1_000_000, 1),
        step=0.1,
        help="The top 1% of prices is off the scale by default.",
    )

shown = all_deals[
    all_deals["date"].dt.year.between(*years)
    & all_deals["kind"].isin(kinds)
    & (all_deals["price"] <= max_price * 1_000_000)
].copy()
shown["lat"] = shown["street"].map(lambda s: placed.get(s, (None, None))[0])
shown["lon"] = shown["street"].map(lambda s: placed.get(s, (None, None))[1])
on_map = shown.dropna(subset=["lat", "lon"])

# ------------------------------------------------------------------ headline numbers
m1, m2, m3, m4 = st.columns(4)
m1.metric("Deals", f"{len(shown):,}")
m2.metric("Streets", f"{shown['street'].nunique():,}")
m3.metric("Median price", f"₪{shown['price'].median():,.0f}" if len(shown) else "–")
m4.metric(
    "Median area", f"{shown['area_m2'].median():,.0f} m²" if shown["area_m2"].notna().any() else "–"
)

# ------------------------------------------------------------------ map
if on_map.empty:
    st.warning("No deals in this selection can be placed on the map.")
else:
    fmap = folium.Map(location=(on_map["lat"].mean(), on_map["lon"].mean()), zoom_start=14)
    heat = [[r.lat, r.lon, r.price / 1_000_000] for r in on_map.itertuples()]
    HeatMap(heat, radius=18, blur=14).add_to(fmap)
    # returned_objects=[] stops map panning from rerunning the whole page.
    st_folium(fmap, height=600, use_container_width=True, returned_objects=[])
    st.caption(
        "Heat shows where deals were recorded, weighted by price. Each deal is placed on its "
        "street's centre, not its door."
    )

if len(on_map) < len(shown):
    st.caption(
        f"{len(shown) - len(on_map):,} deals are not on the map: their street has no coordinates "
        "in data/street_coordinates.csv."
    )

# ------------------------------------------------------------------ table
st.subheader("Deals")
st.dataframe(
    shown.sort_values("date", ascending=False)[
        ["date", "street", "kind", "price", "area_m2", "floor", "building_year"]
    ],
    hide_index=True,
    width="stretch",
    column_config={
        "date": st.column_config.DatetimeColumn("Date", format="DD/MM/YYYY"),
        "street": "Street",
        "kind": "Kind",
        "price": st.column_config.NumberColumn("Price (₪)", format="₪%d"),
        "area_m2": st.column_config.NumberColumn("Area (m²)", format="%.0f"),
        "floor": "Floor",
        "building_year": st.column_config.NumberColumn("Built", format="%d"),
    },
)

with st.expander("About this data"):
    st.markdown(
        f"""
- **Source:** the nadlan dataset on [odata.org.il](https://www.odata.org.il/dataset/nadlan),
  published by the Israel Tax Authority under Creative Commons Attribution.
- **Coverage:** Tel Aviv–Yafo records, sales dated {first_year} to {last_year}. The most recent
  sale in this copy is {all_deals["date"].max():%d/%m/%Y}, so the dataset is not current.
- **Location:** records name a street but no house number. Each street is placed at its centre
  using OpenStreetMap's Nominatim geocoder, once, into `data/street_coordinates.csv`.
- **Area** is the floor area in m² as recorded. **Built** is the building year as recorded.
  Some values are missing or implausible in the source.
- **Not the live nadlan.gov.il site:** that site's deal feed needs a signed token and a
  reCAPTCHA check, so this app reads the published dataset instead.
"""
    )
