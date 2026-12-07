"""Live aircraft radar on a map, from the adsb.lol feed.

Civil aircraft near a chosen point, with a short trail behind each one, plus military
aircraft worldwide. Israeli airlines are drawn in gold. Routes (origin and destination)
come from adsbdb, and are cached and shared between visitors.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import adsb
import pandas as pd
import pydeck as pdk
import streamlit as st

DEFAULT_LAT, DEFAULT_LON = 31.5, 34.9  # centre of Israel
DEFAULT_RADIUS_NM = 250
TRAIL_POINTS = 20
CIVIL_ICON = "https://img.icons8.com/m_outlined/512/FFFFFF/airplane-mode-on.png"
ISRAELI_ICON = "https://img.icons8.com/m_outlined/512/FFD700/airplane-mode-on.png"
MILITARY_ICON = "https://img.icons8.com/m_outlined/512/FF0000/fighter-jet.png"
ROUTE_COLUMNS = (
    "From",
    "To",
    "From_Name",
    "To_Name",
    "Airline",
    "airline_country",
    "From_lat",
    "From_lon",
    "To_lat",
    "To_lon",
)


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
    """Adds the route columns and an ``is_il`` flag (Israeli carrier) to every aircraft."""
    df = df.copy()
    found = [routes.get(c) or {} for c in df["flight"]]
    for column in ROUTE_COLUMNS:
        fallback = "---" if column in ("From", "To") else None
        df[column] = [row.get(column, fallback) for row in found]
    df["is_il"] = [
        adsb.is_israeli(c, k or "") for c, k in zip(df["flight"], df["airline_country"], strict=True)
    ]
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


def icon(url: str, anchor_y: int) -> dict:
    """The anchor is where the icon sits on its position (64 = centre)."""
    return {"url": url, "width": 128, "height": 128, "anchorX": 64, "anchorY": anchor_y}


def civil_map(
    df: pd.DataFrame, trails: dict, lat: float, lon: float, show_routes: bool
) -> pdk.Deck:
    df = df.assign(
        icon_data=[icon(ISRAELI_ICON if il else CIVIL_ICON, 128) for il in df["is_il"]]
    )
    layers = [
        pdk.Layer(
            "PathLayer",
            [{"path": t} for t in trails.values() if len(t) > 1],
            get_path="path",
            get_color=[0, 255, 255, 150],
            width_min_pixels=2,
        )
    ]
    if show_routes:
        routes = [
            {
                "path": adsb.great_circle(r.From_lat, r.From_lon, r.To_lat, r.To_lon),
                "color": [255, 215, 0, 90] if r.is_il else [180, 180, 255, 70],
            }
            for r in df.itertuples()
            if pd.notna(r.From_lat) and pd.notna(r.To_lat)
        ]
        layers.append(
            pdk.Layer(
                "PathLayer",
                routes,
                get_path="path",
                get_color="color",
                width_min_pixels=1,
            )
        )
    layers.append(
        pdk.Layer(
            "IconLayer",
            df,
            get_icon="icon_data",
            get_position="[lon, lat]",
            get_size=5,
            size_scale=10,
            get_angle="track",
            pickable=True,
        )
    )
    return pdk.Deck(
        map_style=None,
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=6),
        tooltip={
            "text": "Flight: {flight}\nAirline: {Airline}\nRoute: {From} -> {To}\n"
            "From: {From_Name}\nTo: {To_Name}\nAltitude: {alt_baro} ft"
        },
    )


def military_map(df: pd.DataFrame, lat: float, lon: float) -> pdk.Deck:
    df = df.assign(icon_data=[icon(MILITARY_ICON, 64)] * len(df))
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


def live_view(
    lat: float,
    lon: float,
    radius_nm: int,
    show_military: bool,
    only_israeli: bool,
    show_routes: bool,
) -> None:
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
        trails = update_trails(df)  # trails follow every aircraft, filter or not
        view = df[df["is_il"]] if only_israeli else df

        if view.empty:
            st.info("No Israeli airlines in range right now.")
        else:
            n_il = int(view["is_il"].sum())
            n_routes = int(view["From"].ne("---").sum())
            st.caption(
                f"{len(view)} aircraft · {n_il} Israeli (gold) · {n_routes} with a known route"
            )
            shown = set(view["hex"])
            map_col, table_col = st.columns([2, 1])
            with map_col:
                st.pydeck_chart(
                    civil_map(
                        view,
                        {h: t for h, t in trails.items() if h in shown},
                        lat,
                        lon,
                        show_routes,
                    ),
                    height=600,
                )
            with table_col:
                st.subheader("✈️ Live feed")
                st.dataframe(
                    view[["flight", "Airline", "From", "To", "alt_baro", "gs", "track"]].rename(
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
    st.title("✈️ Live aircraft radar — Israel")

    st.sidebar.header("Radar settings")
    lat = st.sidebar.number_input("Your latitude", value=DEFAULT_LAT, format="%.4f")
    lon = st.sidebar.number_input("Your longitude", value=DEFAULT_LON, format="%.4f")
    radius_nm = st.sidebar.slider("Search radius (NM)", 1, 250, DEFAULT_RADIUS_NM)
    refresh_s = st.sidebar.slider("Refresh interval (sec)", 5, 60, 10)
    only_israeli = st.sidebar.toggle("Only Israeli airlines", value=False)
    show_routes = st.sidebar.toggle("Draw planned routes", value=True)
    show_military = st.sidebar.toggle("Show military aircraft", value=True)
    st.sidebar.caption("Data: adsb.lol and adsbdb. Refreshes on its own; your map position is kept.")

    refreshing = st.fragment(run_every=refresh_s)(live_view)
    refreshing(lat, lon, radius_nm, show_military, only_israeli, show_routes)


main()
