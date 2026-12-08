"""Sky Radar: every Israeli flight in the air, live over Israel and worldwide.

Civil aircraft within 250 NM of a chosen point come live from adsb.lol, with a short
trail behind each one; every other aircraft in the world comes from an OpenSky snapshot
taken at most every 15 minutes (see world_feed.py); military aircraft worldwide come from
adsb.lol. Israeli carriers are gold wherever they are. Routes (origin and destination)
come from adsbdb, and are cached and shared between visitors.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import adsb
import pandas as pd
import pydeck as pdk
import streamlit as st
import schedule
import world_feed

DEFAULT_LAT, DEFAULT_LON = 31.5, 34.9  # centre of Israel
DEFAULT_RADIUS_NM = 250
TRAIL_POINTS = 20
TZ = ZoneInfo("Asia/Jerusalem")
GOLD, INK, MUTED, RED = "#e6c36a", "#efefef", "#9c9c9c", "#eb6263"  # GOLD = theme primaryColor
GOLD_RGB = [230, 195, 106]
AIRLINE_NAMES = {"ELY": "El Al", "AIZ": "Arkia", "ISR": "Israir", "SDR": "Sun d'Or", "HFA": "Air Haifa"}
VIEWS = {  # label: (latitude, longitude, zoom); the Israel view follows the live centre
    "🇮🇱 Israel": (DEFAULT_LAT, DEFAULT_LON, 6.2),
    "🌍 Europe & Middle East": (40.0, 24.0, 3.4),
    "🌐 World": (25.0, 15.0, 1.2),
}
DEFAULT_VIEW = "🌍 Europe & Middle East"
ROUTE_COLUMNS = (
    "From",
    "To",
    "From_Name",
    "To_Name",
    "From_City",
    "To_City",
    "Airline",
    "airline_country",
    "From_lat",
    "From_lon",
    "To_lat",
    "To_lon",
)
# Only these columns go to the browser for the map: the worldwide layer has over 10,000 rows.
MAP_COLUMNS = ["lon", "lat", "angle", "flight", "Airline", "Route", "alt_text", "gs_text"]
TOOLTIP = {
    "html": "<b>{flight}</b> <span style='color:#9c9c9c'>{Airline}</span><br/>{Route}"
    "<br/><span style='color:#9c9c9c'>{alt_text} · {gs_text}</span>",
    "style": {
        "backgroundColor": "#191919",
        "color": INK,
        "fontSize": "12px",
        "border": "1px solid #303030",
        "borderRadius": "8px",
        "padding": "6px 9px",
    },
}
# A plane pointing north, drawn here so the map needs no outside images.
PLANE_PATH = (
    "M12 2 L13.5 9 L22 14 L22 16 L13.5 13.5 L13.5 19 L16 21 L16 22.5 L12 21.5 L8 22.5 "
    "L8 21 L10.5 19 L10.5 13.5 L2 16 L2 14 L10.5 9 Z"
)

log = logging.getLogger("flight_radar")


def plane_icon(color: str) -> dict:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24">'
        f'<path d="{PLANE_PATH}" fill="{color}" stroke="#0b0b0b" stroke-width="0.7"/></svg>'
    )
    url = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return {"url": url, "width": 64, "height": 64, "anchorX": 32, "anchorY": 32}


ICON_ISRAELI, ICON_LIVE, ICON_MILITARY = plane_icon(GOLD), plane_icon(INK), plane_icon(RED)

CSS = """
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1500px;}
.fr-hero h1 {font-size: 2.1rem; margin: 0; padding: 0; letter-spacing: -0.02em;}
.fr-hero p {color: #9c9c9c; margin: .15rem 0 .9rem;}
.fr-status {font-size: .85rem; color: #9c9c9c; margin: .1rem 0 .7rem;}
.fr-dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 7px;
         background: #4ccb7a; box-shadow: 0 0 0 3px rgba(76, 203, 122, .2);}
.fr-dot.down {background: #eb6263; box-shadow: 0 0 0 3px rgba(235, 98, 99, .2);}
.fr-legend {display: flex; gap: 18px; flex-wrap: wrap; font-size: .8rem; color: #9c9c9c; margin-top: .5rem;}
.fr-legend i {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px;
              vertical-align: -1px;}
.fr-legend i.line {height: 2px; width: 16px; border-radius: 1px; vertical-align: 3px;}
.fr-section {font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: #9c9c9c;
             margin: 1.1rem 0 .5rem;}
.fr-grid {display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px;}
.fr-card {background: #191919; border: 1px solid #303030; border-radius: 12px; padding: 12px 14px;}
.fr-top {display: flex; align-items: center; gap: 8px; font-size: .85rem;}
.fr-flight {font-weight: 700; font-size: 1rem; color: #efefef;}
.fr-air {color: #9c9c9c; flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.fr-tag {font-size: .62rem; letter-spacing: .06em; padding: 2px 7px; border-radius: 999px;
         border: 1px solid #303030; color: #9c9c9c;}
.fr-tag.live {color: #4ccb7a; border-color: rgba(76, 203, 122, .45);}
.fr-route {display: flex; align-items: center; justify-content: space-between; margin: 10px 0 9px;}
.fr-route b {display: block; font-size: 1.35rem; color: #efefef; letter-spacing: .02em;}
.fr-route small {color: #9c9c9c; font-size: .75rem;}
.fr-route .end {text-align: right;}
.fr-route .fr-plane {color: #e6c36a; font-size: 1.1rem;}
.fr-bar {height: 4px; background: #303030; border-radius: 2px; overflow: hidden;}
.fr-bar div {height: 100%; background: #e6c36a;}
.fr-meta {font-size: .78rem; color: #9c9c9c; margin-top: 8px;}
</style>
"""


@st.cache_resource
def route_cache() -> adsb.RouteCache:
    return adsb.RouteCache()


@st.cache_data(ttl=10, show_spinner=False)
def nearby_aircraft(lat: float, lon: float, radius_nm: int) -> list[dict] | None:
    return adsb.nearby(lat, lon, radius_nm)


@st.cache_data(ttl=30, show_spinner=False)
def military_aircraft() -> list[dict] | None:
    return adsb.military()


@st.cache_data(ttl=60, show_spinner=False)
def world_aircraft() -> tuple[list[dict], str | None]:
    world_feed.refresh_in_background(log.info)  # fetches only when the snapshot is due
    return world_feed.load()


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


def decorate(df: pd.DataFrame) -> pd.DataFrame:
    """Display columns: airline name, route text, altitude and speed text, icon angle, progress."""
    df = df.copy()
    df["Airline"] = [
        a or (AIRLINE_NAMES.get(c[:3].upper(), "") if il else "")
        for a, c, il in zip(df["Airline"].fillna(""), df["flight"], df["is_il"], strict=True)
    ]
    df["Route"] = [f"{f} → {t}" if f != "---" else "" for f, t in zip(df["From"], df["To"], strict=True)]
    df["alt_text"] = [
        "on ground" if g else f"{int(a):,} ft" for a, g in zip(df["alt_baro"], df["on_ground"], strict=True)
    ]
    df["gs_text"] = [f"{int(s)} kt" for s in df["gs"]]
    df["angle"] = (360 - df["track"]) % 360  # deck.gl turns icons anticlockwise
    df["progress"] = pd.to_numeric(
        [
            round(100 * adsb.route_progress(fa, fo, ta, to, la, lo))
            if pd.notna(fa) and pd.notna(ta)
            else None
            for fa, fo, ta, to, la, lo in zip(
                df["From_lat"], df["From_lon"], df["To_lat"], df["To_lon"], df["lat"], df["lon"], strict=True
            )
        ],
        errors="coerce",
    )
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


def base_deck(layers: list, lat: float, lon: float, zoom: float) -> pdk.Deck:
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
        map_style=None,  # Streamlit then draws its own basemap in the theme's dark style
        tooltip=TOOLTIP,
    )


def civil_map(
    df: pd.DataFrame,
    trails: dict,
    view: tuple[float, float, float],
    centre: tuple[float, float],
    radius_nm: int,
    show_routes: bool,
) -> pdk.Deck:
    # Live aircraft and Israeli carriers get plane icons; the rest of the world, small dots.
    planes = df[~df["world"] | df["is_il"]]
    dots = df[df["world"] & ~df["is_il"]]
    layers = [
        pdk.Layer(  # the edge of the live feed
            "ScatterplotLayer",
            [{"p": [centre[1], centre[0]]}],
            get_position="p",
            get_radius=radius_nm * 1852,
            filled=False,
            stroked=True,
            get_line_color=[*GOLD_RGB, 70],
            line_width_min_pixels=1,
        ),
        pdk.Layer(
            "PathLayer",
            [{"path": t} for t in trails.values() if len(t) > 1],
            get_path="path",
            get_color=[120, 200, 255, 140],
            width_min_pixels=2,
        ),
    ]
    if show_routes:
        routes = [
            {
                "path": adsb.great_circle(r.From_lat, r.From_lon, r.To_lat, r.To_lon),
                "color": [*GOLD_RGB, 110] if r.is_il else [150, 160, 190, 45],
            }
            for r in df.itertuples()
            if pd.notna(r.From_lat) and pd.notna(r.To_lat)
        ]
        layers.append(
            pdk.Layer("PathLayer", routes, get_path="path", get_color="color", width_min_pixels=1)
        )
    if not dots.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                dots[MAP_COLUMNS],
                get_position="[lon, lat]",
                get_fill_color=[140, 155, 185, 150],
                get_radius=3000,
                radius_min_pixels=1.2,
                radius_max_pixels=3.5,
                pickable=True,
            )
        )
    layers.append(
        pdk.Layer(
            "IconLayer",
            planes[MAP_COLUMNS].assign(
                icon_data=[ICON_ISRAELI if il else ICON_LIVE for il in planes["is_il"]],
                size=[26 if il else 18 for il in planes["is_il"]],
            ),
            get_icon="icon_data",
            get_position="[lon, lat]",
            get_size="size",
            get_angle="angle",
            pickable=True,
        )
    )
    return base_deck(layers, *view)


def military_map(df: pd.DataFrame, lat: float, lon: float) -> pdk.Deck:
    df = df.assign(
        icon_data=[ICON_MILITARY] * len(df),
        angle=(360 - df["track"]) % 360,
        Airline=df["t"].fillna(""),
        Route=df["r"].fillna(""),
        alt_text=[f"{int(a):,} ft" for a in df["alt_baro"]],
        gs_text=[f"{int(s)} kt" for s in df["gs"]],
    )
    layer = pdk.Layer(
        "IconLayer",
        df[[*MAP_COLUMNS, "icon_data"]],
        get_icon="icon_data",
        get_position="[lon, lat]",
        get_size=20,
        get_angle="angle",
        pickable=True,
    )
    return base_deck([layer], lat, lon, 2.2)


def clock(fetched_at: str | None) -> str:
    if not fetched_at:
        return "not yet"
    return datetime.fromisoformat(fetched_at).astimezone(TZ).strftime("%H:%M")


def card_html(r) -> str:
    e = html.escape
    known = r.From != "---"
    pct = None if pd.isna(r.progress) else int(r.progress)
    tag = '<span class="fr-tag live">LIVE</span>' if not r.world else '<span class="fr-tag">SNAPSHOT</span>'
    start = f"<div><b>{e(r.From)}</b><small>{e(r.From_City or '')}</small></div>" if known else "<div><b>—</b></div>"
    end = (
        f"<div class='end'><b>{e(r.To)}</b><small>{e(r.To_City or '')}</small></div>"
        if known
        else "<div class='end'><b>—</b></div>"
    )
    progress = f"{pct}% of the way" if pct is not None else "route not known"
    return (
        "<div class='fr-card'>"
        f"<div class='fr-top'><span class='fr-flight'>{e(r.flight)}</span>"
        f"<span class='fr-air'>{e(r.Airline)}</span>{tag}</div>"
        f"<div class='fr-route'>{start}<div class='fr-plane'>✈</div>{end}</div>"
        f"<div class='fr-bar'><div style='width:{pct or 0}%'></div></div>"
        f"<div class='fr-meta'>{progress} · {e(r.alt_text)} · {e(r.gs_text)}</div>"
        "</div>"
    )


@st.cache_data(ttl=300, show_spinner=False)
def schedule_table() -> pd.DataFrame | None:
    """The Airports Authority flight table, refreshed every five minutes. None if unreachable."""
    try:
        return schedule.fetch()
    except Exception:  # data.gov.il down: the live map still works without the schedule
        log.warning("schedule fetch failed", exc_info=True)
        return None


def schedule_panel(il: pd.DataFrame, table: pd.DataFrame, now: datetime) -> None:
    """Scheduled times and status for the Israeli flights in the air, matched by flight number."""
    rows = []
    for r in il.itertuples():
        leg = schedule.match(r.flight, table, now)
        if leg is None:
            continue
        delay = schedule.delay_minutes(leg)
        rows.append({
            "Flight": r.flight,
            "Route": f"{r.From} → {r.To}",
            "Scheduled": leg["scheduled"].strftime("%H:%M"),
            "Expected": leg["expected"].strftime("%H:%M") if pd.notna(leg["expected"]) else "",
            "Delay (min)": delay,
            "Status": leg["status"].title(),
            "Terminal": leg["terminal"],
        })
    if not rows:
        st.caption("No Israeli flight in the air matches a scheduled leg in the Airports Authority table.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Delay (min)": st.column_config.NumberColumn(format="%+d"),
    })
    st.caption("Matched by airline and flight number, to the scheduled leg nearest now. "
               "Times are Israel local time. Source: Israel Airports Authority, data.gov.il.")


def board_tab(table: pd.DataFrame | None, now: datetime) -> None:
    """Ben Gurion-style board: arrivals and departures around now, from the Airports Authority table."""
    if table is None:
        st.warning("The Airports Authority table is not reachable right now. Try again in a few minutes.")
        return
    board = schedule.board(table, now)
    if board.empty:
        st.info("No flights in the table for this time window.")
        return
    which = st.radio("Show", ["All", "Arrivals", "Departures"], horizontal=True, key="board_which")
    if which != "All":
        board = board[board["direction"] == ("A" if which == "Arrivals" else "D")]
    view = pd.DataFrame({
        "Time": board["scheduled"].dt.strftime("%a %H:%M"),
        "Expected": board["expected"].dt.strftime("%H:%M").fillna(""),
        "": board["direction"].map({"A": "Arrival", "D": "Departure"}),
        "Flight": board["airline"] + " " + board["number"],
        "Airline": board["operator"].str.title(),
        "Other airport": board["other_city"].str.title() + " (" + board["other_iata"] + ")",
        "Status": board["status"].str.title(),
        "Terminal": board["terminal"],
    })
    st.dataframe(view, hide_index=True, height=520, width="stretch")
    st.caption("Rolling window from 2 hours ago to 6 hours ahead. Source: Israel Airports Authority, data.gov.il.")


def israeli_flights(df: pd.DataFrame) -> None:
    il = df[df["is_il"]]
    if il.empty:
        st.info("No Israeli flights in view right now.")
        return
    groups = [
        ("Inbound to Ben Gurion", il[il["To"] == "TLV"].sort_values("progress", ascending=False)),
        ("Outbound from Ben Gurion", il[(il["From"] == "TLV") & (il["To"] != "TLV")].sort_values("progress")),
        ("Other routes", il[(il["From"] != "TLV") & (il["To"] != "TLV") & (il["From"] != "---")]),
        ("Route not known", il[il["From"] == "---"]),
    ]
    for title, rows in groups:
        if rows.empty:
            continue
        cards = "".join(card_html(r) for r in rows.itertuples())
        st.markdown(
            f"<div class='fr-section'>{title} · {len(rows)}</div><div class='fr-grid'>{cards}</div>",
            unsafe_allow_html=True,
        )


def all_aircraft(df: pd.DataFrame) -> None:
    query = st.text_input(
        "Search", placeholder="Flight, airline or airport, e.g. ELY, Arkia, CDG", label_visibility="collapsed"
    ).strip().lower()
    table = df.assign(Seen=df["world"].map({False: "live", True: "snapshot"}))
    if query:
        haystack = (table["flight"] + " " + table["Airline"] + " " + table["Route"]).str.lower()
        table = table[haystack.str.contains(query, regex=False)]
    table = table.sort_values(["is_il", "world", "flight"], ascending=[False, True, True])
    st.caption(f"{len(table):,} aircraft")
    st.dataframe(
        table[["flight", "Airline", "Route", "alt_baro", "gs", "track", "progress", "Seen"]],
        column_config={
            "flight": st.column_config.TextColumn("Flight"),
            "Airline": st.column_config.TextColumn("Airline"),
            "Route": st.column_config.TextColumn("Route"),
            "alt_baro": st.column_config.NumberColumn("Altitude", format="%d ft"),
            "gs": st.column_config.NumberColumn("Speed", format="%d kt"),
            "track": st.column_config.NumberColumn("Heading", format="%d°"),
            "progress": st.column_config.ProgressColumn("Progress", min_value=0, max_value=100, format="%d%%"),
            "Seen": st.column_config.TextColumn("Seen"),
        },
        hide_index=True,
        height=560,
        width="stretch",
    )


def military(show_military: bool, lat: float, lon: float) -> None:
    if not show_military:
        st.caption("Military aircraft are turned off in the settings (sidebar).")
        return
    records = military_aircraft()
    mil = adsb.aircraft_frame(records or [])
    if records is None:
        st.warning("The military feed is not responding. Retrying on the next refresh.")
        return
    if mil.empty:
        st.info("No military aircraft reported right now.")
        return
    st.caption(f"{len(mil)} military aircraft worldwide, from adsb.lol")
    st.pydeck_chart(military_map(mil, lat, lon), height=520)
    st.dataframe(
        mil[["r", "t", "alt_baro", "gs", "track"]],
        column_config={
            "r": st.column_config.TextColumn("Registration"),
            "t": st.column_config.TextColumn("Type"),
            "alt_baro": st.column_config.NumberColumn("Altitude", format="%d ft"),
            "gs": st.column_config.NumberColumn("Speed", format="%d kt"),
            "track": st.column_config.NumberColumn("Heading", format="%d°"),
        },
        hide_index=True,
        height=360,
        width="stretch",
    )


def live_view(
    lat: float,
    lon: float,
    radius_nm: int,
    view_name: str,
    show_world: bool,
    only_israeli: bool,
    show_routes: bool,
    show_military: bool,
) -> None:
    """Redrawn on every refresh by the fragment below, not by the whole page."""
    records = nearby_aircraft(round(lat, 4), round(lon, 4), radius_nm)
    world, world_at = world_aircraft() if show_world else ([], None)
    live_hexes = {r.get("hex") for r in records or []}
    merged = [dict(r, world=False) for r in records or []] + [
        dict(w, world=True) for w in world if w.get("hex") not in live_hexes
    ]
    df = adsb.aircraft_frame(merged)

    now = datetime.now(TZ).strftime("%H:%M:%S")
    dot = "<span class='fr-dot down'></span>" if records is None else "<span class='fr-dot'></span>"
    live_state = "Live feed not responding, retrying" if records is None else "Live"
    world_state = f" · worldwide snapshot {clock(world_at)}" if show_world else ""
    st.markdown(
        f"<div class='fr-status'>{dot}{live_state} · updated {now}{world_state}</div>",
        unsafe_allow_html=True,
    )
    if df.empty:
        st.info("No aircraft in range right now.")
        return

    df["world"] = df["world"].fillna(False).astype(bool)
    # Routes for live aircraft, and for Israeli carriers anywhere in the world.
    wanted = sorted(
        {c for c, w in zip(df["flight"], df["world"], strict=True) if c and (not w or adsb.is_israeli(c))}
    )
    df = decorate(add_routes(df, route_cache().lookup(wanted)))
    trails = update_trails(df[~df["world"]])  # world positions are 15 minutes apart
    shown = df[df["is_il"]] if only_israeli else df

    airborne = df[~df["on_ground"]]
    kpis = st.columns(5)
    kpis[0].metric("Israeli flights in the air", int(airborne["is_il"].sum()), border=True)
    kpis[1].metric("Inbound to Ben Gurion", int((airborne["To"] == "TLV").sum()), border=True)
    kpis[2].metric("Outbound from Ben Gurion", int((airborne["From"] == "TLV").sum()), border=True)
    kpis[3].metric(f"Live within {radius_nm} NM", int((~df["world"]).sum()), border=True)
    kpis[4].metric(
        "Worldwide",
        f"{int(df['world'].sum()):,}" if show_world else "off",
        help="Every aircraft the OpenSky Network sees, refreshed every 15 minutes (its free limit).",
        border=True,
    )

    tab_map, tab_il, tab_board, tab_all, tab_mil = st.tabs(
        ["🗺️ Map", "🇮🇱 Israeli flights", "🛬 Ben Gurion board", "📋 All aircraft", "🛩️ Military"])
    with tab_map:
        view = (lat, lon, VIEWS[view_name][2]) if view_name.startswith("🇮🇱") else VIEWS[view_name]
        visible = set(shown["hex"])
        st.pydeck_chart(
            civil_map(
                shown,
                {h: t for h, t in trails.items() if h in visible},
                view,
                (lat, lon),
                radius_nm,
                show_routes,
            ),
            height=640,
        )
        st.markdown(
            "<div class='fr-legend'>"
            f"<span><i style='background:{GOLD}'></i>Israeli carriers</span>"
            f"<span><i style='background:{INK}'></i>Live within {radius_nm} NM</span>"
            "<span><i style='background:#8c9bb9'></i>Worldwide snapshot</span>"
            f"<span><i class='line' style='background:{GOLD}'></i>Israeli routes</span>"
            "<span><i class='line' style='background:#78c8ff'></i>Recent track</span>"
            f"<span><i class='line' style='background:{GOLD};opacity:.4'></i>Live feed edge</span>"
            "</div>",
            unsafe_allow_html=True,
        )
    with tab_il:
        table = schedule_table()
        now_local = datetime.now(TZ)
        if table is not None:
            il_air = airborne[airborne["is_il"]]
            with st.expander("Scheduled times for these flights", expanded=not il_air.empty):
                schedule_panel(il_air, table, now_local)
        israeli_flights(df)
    with tab_board:
        board_tab(schedule_table(), datetime.now(TZ))
    with tab_all:
        all_aircraft(shown)
    with tab_mil:
        military(show_military, lat, lon)


def main() -> None:
    st.set_page_config(
        page_title="Sky Radar · Israel and worldwide",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='fr-hero'><h1>✈️ Sky Radar</h1>"
        "<p>Every El Al, Arkia, Israir, Sun d'Or and Air Haifa flight in the air, "
        "live over Israel and worldwide.</p></div>",
        unsafe_allow_html=True,
    )

    controls = st.columns([2.4, 1, 1, 1], vertical_alignment="center")
    with controls[0]:
        view_name = (
            st.segmented_control("Map view", list(VIEWS), default=DEFAULT_VIEW, label_visibility="collapsed")
            or DEFAULT_VIEW
        )
    with controls[1]:
        show_world = st.toggle("Worldwide", value=True, help="Every aircraft OpenSky sees, every 15 minutes")
    with controls[2]:
        only_israeli = st.toggle("Israeli only", value=False)
    with controls[3]:
        show_routes = st.toggle("Routes", value=True)

    with st.sidebar:
        st.header("Settings")
        lat = st.number_input("Live centre latitude", value=DEFAULT_LAT, format="%.4f")
        lon = st.number_input("Live centre longitude", value=DEFAULT_LON, format="%.4f")
        radius_nm = st.slider("Live radius (NM)", 1, 250, DEFAULT_RADIUS_NM)
        refresh_s = st.slider("Refresh every (sec)", 5, 60, 10)
        show_military = st.toggle("Military aircraft", value=True)
        st.caption(
            "Live within 250 NM: adsb.lol, every few seconds. Worldwide: OpenSky Network, "
            "a snapshot every 15 minutes (its free limit). Routes: adsbdb."
        )

    refreshing = st.fragment(run_every=refresh_s)(live_view)
    refreshing(lat, lon, radius_nm, view_name, show_world, only_israeli, show_routes, show_military)


main()
