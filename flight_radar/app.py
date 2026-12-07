"""Live aircraft radar on a map, from the adsb.lol feed.

Civil aircraft near a chosen point, with a short trail behind each one, plus military
aircraft worldwide. Routes (origin and destination) come from adsb.lol too, and are
cached and shared between visitors.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import adsb
import pandas as pd
import pydeck as pdk
import streamlit as st

DEFAULT_LAT, DEFAULT_LON = 32.0744, 34.7918  # Tel Aviv
TRAIL_POINTS = 20
CIVIL_ICON = "https://img.icons8.com/m_outlined/512/FFFFFF/airplane-mode-on.png"
MILITARY_ICON = "https://img.icons8.com/m_outlined/512/FF0000/fighter-jet.png"


@st.cache_resource
def route_cache() -> adsb.RouteCache:
    return adsb.RouteCache()


@st.cache_data(ttl=10, show_spinner=False)
def nearby_aircraft(lat: float, lon: float, radius_nm: int) -> list[dict] | None:
    return adsb.nearby(lat, lon, radius_nm)


@st.cache_data(ttl=30, show_spinner=False)
def military_aircraft() -> list[dict] | None:
    return adsb.military()


def add_routes(df: pd.DataFrame, routes: dict[str, dict]) -> pd.DataFrame:
    df = df.copy()
    for column in ("From", "To", "From_Name", "To_Name"):
        df[column] = df["flight"].map(lambda c, col=column: routes.get(c, {}).get(col, "---"))
    return df


def update_trails(df: pd.DataFrame) -> dict[str, list[list[float]]]:
    """Keep the last few positions of every aircraft still on screen."""
    trails: dict[str, list[list[float]]] = st.session_state.setdefault("trails", {})
    for hex_id, lat, lon in zip(df["hex"], df["lat"], df["lon"], strict=True):
        point = [lon, lat]
        trail = trails.setdefault(hex_id, [])
        if not trail or trail[-1] != point:
            trail.append(point)
            del trail[:-TRAIL_POINTS]
    active = set(df["hex"])
    for hex_id in list(trails):
        if hex_id not in active:
            del trails[hex_id]
    return trails


def icon_column(df: pd.DataFrame, url: str, anchor_y: int) -> list[dict]:
    """One icon per row. The anchor is where the icon sits on its position (64 = centre)."""
    icon = {"url": url, "width": 128, "height": 128, "anchorX": 64, "anchorY": anchor_y}
    return [icon] * len(df)


def civil_map(df: pd.DataFrame, trails: dict, lat: float, lon: float) -> pdk.Deck:
    df = df.assign(icon_data=icon_column(df, CIVIL_ICON, anchor_y=128))
    trail_layer = pdk.Layer(
        "PathLayer",
        [{"path": t} for t in trails.values() if len(t) > 1],
        get_path="path",
        get_color=[0, 255, 255, 150],
        width_min_pixels=2,
    )
    plane_layer = pdk.Layer(
        "IconLayer",
        df,
        get_icon="icon_data",
        get_position="[lon, lat]",
        get_size=5,
        size_scale=10,
        get_angle="track",
        pickable=True,
    )
    return pdk.Deck(
        map_style=None,
        layers=[trail_layer, plane_layer],
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=8),
        tooltip={
            "text": "Flight: {flight}\nRoute: {From} -> {To}\n"
            "From: {From_Name}\nTo: {To_Name}\nAltitude: {alt_baro} ft"
        },
    )


def military_map(df: pd.DataFrame, lat: float, lon: float) -> pdk.Deck:
    df = df.assign(icon_data=icon_column(df, MILITARY_ICON, anchor_y=64))
    layer = pdk.Layer(
        "IconLayer",
        df,
        get_icon="icon_data",
        get_position="[lon, lat]",
        get_size=40,
        get_angle="track",
        pickable=True,
    )
    return pdk.Deck(
        map_style=None,
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=3),
        tooltip={"text": "Reg: {r}\nType: {t}\nAlt: {alt_baro} ft"},
    )


def live_view(lat: float, lon: float, radius_nm: int, show_military: bool) -> None:
    """Redrawn on every refresh by the fragment below, not by the whole page."""
    records = nearby_aircraft(round(lat, 4), round(lon, 4), radius_nm)
    df = adsb.aircraft_frame(records or [])
    if records is None:
        st.warning("The aircraft feed is not responding. Retrying on the next refresh.")
    elif df.empty:
        st.info("No aircraft in range right now.")
    else:
        routes = route_cache().lookup(sorted({c for c in df["flight"] if c}))
        df = add_routes(df, routes)
        trails = update_trails(df)

        map_col, table_col = st.columns([2, 1])
        with map_col:
            st.pydeck_chart(civil_map(df, trails, lat, lon), height=600)
        with table_col:
            st.subheader("✈️ Live feed")
            st.dataframe(
                df[["flight", "From", "To", "alt_baro", "gs", "track"]].rename(
                    columns={
                        "flight": "Flight",
                        "alt_baro": "Altitude",
                        "gs": "Speed",
                        "track": "Heading",
                    }
                ),
                hide_index=True,
                height=600,
                width="stretch",
            )

    if show_military:
        military = military_aircraft()
        mil = adsb.aircraft_frame(military or [])
        if military is not None and not mil.empty:
            st.subheader("🛩️ Military aircraft (worldwide)")
            map_col, table_col = st.columns([2, 1])
            with map_col:
                st.pydeck_chart(military_map(mil, lat, lon), height=400)
            with table_col:
                st.dataframe(
                    mil[["r", "t", "alt_baro", "track"]].rename(
                        columns={
                            "r": "Reg",
                            "t": "Type",
                            "alt_baro": "Altitude",
                            "track": "Heading",
                        }
                    ),
                    hide_index=True,
                    height=400,
                    width="stretch",
                )


def main() -> None:
    st.set_page_config(page_title="Live aircraft radar", layout="wide")
    st.title("✈️ Live aircraft radar")

    st.sidebar.header("Radar settings")
    lat = st.sidebar.number_input("Your latitude", value=DEFAULT_LAT, format="%.4f")
    lon = st.sidebar.number_input("Your longitude", value=DEFAULT_LON, format="%.4f")
    radius_nm = st.sidebar.slider("Search radius (NM)", 1, 250, 100)
    refresh_s = st.sidebar.slider("Refresh interval (sec)", 5, 60, 10)
    show_military = st.sidebar.toggle("Show military aircraft", value=True)
    st.sidebar.caption("Data: adsb.lol. Refreshes on its own; your map position is kept.")

    refreshing = st.fragment(run_every=refresh_s)(live_view)
    refreshing(lat, lon, radius_nm, show_military)


main()
