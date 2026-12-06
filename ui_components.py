"""
Shared building blocks.

* The Streamlit caching boundary: every Stride API call goes through a cached
  function here, so all visitors share one upstream request per cache window.
* Reusable widgets: page header, stat tiles, map, legend, bar chart, footer.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from api_client import StrideAPIError, StrideClient, StrideValidationError
from config import (
    AXIS,
    CACHE_TTL_LIVE_SEC,
    CACHE_TTL_REFERENCE_SEC,
    CACHE_TTL_ROUTES_SEC,
    CACHE_TTL_SHAPE_SEC,
    DISK_CACHE_DIR,
    DISK_CACHE_KEEP_DAYS,
    GRID,
    INK,
    INK_2,
    ISRAEL_TIMEZONE,
    PLACES,
    SERIES_1,
    SURFACE,
)
from data_processor import (
    RouteGeometry,
    attach_route_info,
    build_route_geometry,
    build_routes_table,
    haversine_bbox,
    sanitize_siri,
)

log = logging.getLogger(__name__)

FONT_STACK = "system-ui, -apple-system, 'Segoe UI', sans-serif"


# ===========================================================================
#  Time helpers
# ===========================================================================

def israel_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ISRAEL_TIMEZONE)


def israel_today() -> str:
    return israel_now().strftime("%Y-%m-%d")


# ===========================================================================
#  API client
# ===========================================================================

@st.cache_resource(show_spinner=False)
def get_client() -> StrideClient:
    """One pooled HTTP client for the whole server process."""
    return StrideClient()


def report_api_error(err: StrideAPIError, *, where: str) -> None:
    """Surface an API failure consistently. Caller decides whether to stop()."""
    if isinstance(err, StrideValidationError):
        st.warning(f"The transit data service rejected the request for {where}.", icon="⚠️")
        with st.expander("Details", expanded=False):
            st.json(err.details if err.details is not None else str(err))
    else:
        st.warning(
            f"The transit data service didn't answer in time ({where}). "
            "It has slow spells; try again in a minute.",
            icon="⏳",
        )


# ===========================================================================
#  Reference data on disk: data/<Israel date>/routes.json, stops.json
# ===========================================================================

_DAY_DIR = re.compile(r"\d{4}-\d{2}-\d{2}")


def _day_file(day: str, name: str) -> str:
    return os.path.join(DISK_CACHE_DIR, day, name)


def _write_json_atomic(path: str, data: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _cached_days(name: str) -> list[str]:
    if not os.path.isdir(DISK_CACHE_DIR):
        return []
    return sorted(
        d for d in os.listdir(DISK_CACHE_DIR)
        if _DAY_DIR.fullmatch(d) and os.path.exists(_day_file(d, name))
    )


def _prune_old_days() -> None:
    days = sorted(d for d in os.listdir(DISK_CACHE_DIR) if _DAY_DIR.fullmatch(d))
    for old in days[:-DISK_CACHE_KEEP_DAYS]:
        shutil.rmtree(os.path.join(DISK_CACHE_DIR, old), ignore_errors=True)


def _ensure_routes_file(client: StrideClient, day: str) -> bool:
    """Download today's route list if it isn't on disk yet. True if present."""
    path = _day_file(day, "routes.json")
    if os.path.exists(path):
        return True
    data = client.list_all("gtfs_routes/list", {"date_from": day, "date_to": day})
    if not data:  # the day's schedule isn't published yet
        return False
    _write_json_atomic(path, data)
    _prune_old_days()
    return True


@st.cache_resource(show_spinner=False)
def start_reference_warmer() -> threading.Thread:
    """Background thread that keeps today's route list on disk.

    Pages read the newest file available, so a visitor never waits for the
    daily download: right after midnight they get yesterday's list (line
    numbers barely change) until today's lands a few minutes later.
    """
    def loop() -> None:
        client = StrideClient()
        while True:
            try:
                _ensure_routes_file(client, israel_today())
            except Exception:  # noqa: BLE001 - keep the thread alive
                log.exception("route list refresh failed")
            time.sleep(15 * 60)

    thread = threading.Thread(target=loop, name="routes-warmer", daemon=True)
    thread.start()
    return thread


@st.cache_data(ttl=CACHE_TTL_ROUTES_SEC, show_spinner=False)
def get_routes() -> pd.DataFrame:
    """Every route variant in the newest schedule on disk, with parsed endpoints."""
    days = _cached_days("routes.json")
    if not days:
        _ensure_routes_file(get_client(), israel_today())
        days = _cached_days("routes.json")
        if not days:
            return pd.DataFrame()
    return build_routes_table(_read_json(_day_file(days[-1], "routes.json")))


@st.cache_data(ttl=CACHE_TTL_REFERENCE_SEC, show_spinner=False)
def get_stops(day: str) -> pd.DataFrame:
    """All stops in the schedule for `day` (≈30k rows, cached to disk)."""
    path = _day_file(day, "stops.json")
    if os.path.exists(path):
        data = _read_json(path)
    else:
        data = get_client().list_all("gtfs_stops/list", {"date_from": day, "date_to": day})
        if data:
            _write_json_atomic(path, data)
    df = pd.DataFrame(data)
    if not df.empty:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df


def invalidate_reference_caches() -> None:
    """Drop in-memory caches and today's files (admin tool)."""
    get_routes.clear()
    get_stops.clear()
    for name in ("routes.json", "stops.json"):
        path = _day_file(israel_today(), name)
        if os.path.exists(path):
            os.remove(path)


# ===========================================================================
#  Live positions
# ===========================================================================

def _siri_window(lookback_min: int) -> dict:
    now = israel_now()
    # An explicit upper bound keeps the query fast and excludes the feed's
    # handful of pings stamped years in the future.
    return {
        "recorded_at_time_from": (now - pd.Timedelta(minutes=lookback_min)).isoformat(),
        "recorded_at_time_to": now.isoformat(),
        "order_by": "recorded_at_time desc",
    }


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, show_spinner=False)
def fetch_live_pings(place_name: str, lookback_min: int) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Every GPS ping in the area over the last `lookback_min` minutes."""
    place = PLACES[place_name]
    params = _siri_window(lookback_min)
    if place.is_country:
        params["limit"] = 15000  # API maximum
    else:
        params["limit"] = 5000
        params.update(haversine_bbox(place.lat, place.lon, place.radius_km).as_api_params())
    records = get_client().get("siri_vehicle_locations/list", params)
    pings = sanitize_siri(records if isinstance(records, list) else [])
    return attach_route_info(pings, get_routes()), israel_now()


@st.cache_data(ttl=CACHE_TTL_LIVE_SEC, show_spinner=False)
def fetch_line_pings(line_refs: tuple[int, ...], lookback_min: int = 10) -> pd.DataFrame:
    """Pings for specific line variants, anywhere in the country."""
    client = get_client()

    def one(line_ref: int) -> list[dict]:
        params = {**_siri_window(lookback_min), "siri_routes__line_ref": int(line_ref), "limit": 2000}
        data = client.get("siri_vehicle_locations/list", params)
        return data if isinstance(data, list) else []

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(line_refs)))) as pool:
        records = [row for chunk in pool.map(one, line_refs) for row in chunk]
    return attach_route_info(sanitize_siri(records), get_routes())


# ===========================================================================
#  Schedules: route shapes, departures, stop visits
# ===========================================================================

@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, show_spinner=False)
def fetch_route_shape(gtfs_route_id: int) -> RouteGeometry | None:
    """Stops (in order) of the first scheduled trip of a route variant."""
    client = get_client()
    rides = client.get("gtfs_rides/list", {
        "gtfs_route_id": int(gtfs_route_id), "order_by": "start_time asc", "limit": 1,
    })
    if not rides:
        return None
    ride_id = int(rides[0]["id"])
    ride_stops = client.get("gtfs_ride_stops/list", {
        "gtfs_ride_ids": ride_id, "order_by": "stop_sequence asc", "limit": 1000,
    })
    return build_route_geometry(ride_id, ride_stops or [])


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, show_spinner=False)
def fetch_departures(gtfs_route_id: int) -> pd.Series:
    """Scheduled departure times (Israel time) of a route variant's trips."""
    rides = get_client().list_all("gtfs_rides/list", {
        "gtfs_route_id": int(gtfs_route_id), "order_by": "start_time asc",
    })
    times = pd.to_datetime(pd.Series([r.get("start_time") for r in rides]), errors="coerce", utc=True)
    return times.dropna().dt.tz_convert(ISRAEL_TIMEZONE).sort_values().reset_index(drop=True)


@st.cache_data(ttl=CACHE_TTL_SHAPE_SEC, show_spinner=False)
def fetch_stop_visits(place_name: str, day: str, hour_from: int, hour_to: int,
                      radius_km: float = 3.0) -> pd.DataFrame:
    """Every scheduled bus arrival at stops in the area during the window."""
    place = PLACES[place_name]
    bbox = haversine_bbox(place.lat, place.lon, min(radius_km, place.radius_km or radius_km))
    stops = get_stops(day)
    if stops.empty:
        return pd.DataFrame()
    stop_ids = stops.loc[bbox.contains(stops["lat"], stops["lon"]), "id"].astype(int).tolist()
    if not stop_ids:
        return pd.DataFrame()

    start = pd.Timestamp(f"{day} 00:00", tz=ISRAEL_TIMEZONE) + pd.Timedelta(hours=hour_from)
    end = pd.Timestamp(f"{day} 00:00", tz=ISRAEL_TIMEZONE) + pd.Timedelta(hours=hour_to)
    client = get_client()

    def batch(ids: list[int]) -> list[dict]:
        return client.list_all("gtfs_ride_stops/list", {
            "gtfs_stop_ids": ",".join(map(str, ids)),
            "arrival_time_from": start.isoformat(),
            "arrival_time_to": end.isoformat(),
        })

    chunks = [stop_ids[i:i + 50] for i in range(0, len(stop_ids), 50)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for chunk in pool.map(batch, chunks) for row in chunk]

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.rename(columns={
        "gtfs_stop__lat": "lat", "gtfs_stop__lon": "lon",
        "gtfs_stop__name": "name", "gtfs_stop__city": "city",
        "gtfs_route__route_short_name": "line",
    })
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df.dropna(subset=["lat", "lon"])


# ===========================================================================
#  Widgets
# ===========================================================================

_CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2.5rem; max-width: 1360px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.page-title {{ font-size: 2.1rem; font-weight: 650; margin: 0 0 .15rem 0; color: {INK}; }}
.page-sub {{ color: {INK_2}; font-size: 1.02rem; margin: 0 0 1.1rem 0; max-width: 60rem; }}
.hero {{ display: flex; align-items: baseline; flex-wrap: wrap; gap: .2rem .8rem; margin: .2rem 0 .1rem 0; }}
.hero-number {{ font-size: 64px; font-weight: 650; line-height: 1; color: {INK}; }}
.hero-label {{ font-size: 1.3rem; color: {INK}; }}
.hero-sub {{ color: {INK_2}; font-size: .92rem; margin-bottom: .9rem; }}
.legend {{ display: flex; flex-wrap: wrap; gap: .35rem 1.2rem; color: {INK_2}; font-size: .86rem;
           margin: .35rem 0 .25rem 0; align-items: center; }}
.legend .title {{ color: {INK}; font-weight: 600; }}
.legend .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%;
                margin-right: .4rem; vertical-align: -1px; box-shadow: 0 0 0 2px {SURFACE}; }}
.legend .line {{ display: inline-block; width: 18px; height: 3px; border-radius: 2px;
                 margin-right: .4rem; vertical-align: 3px; }}
.legend .ramp {{ display: inline-block; width: 120px; height: 8px; border-radius: 4px;
                 margin: 0 .4rem; vertical-align: 0; }}
.section-title {{ font-size: 1.15rem; font-weight: 600; margin: 1.4rem 0 .2rem 0; color: {INK}; }}
.section-sub {{ color: {INK_2}; font-size: .88rem; margin: 0 0 .5rem 0; }}
.footer {{ color: {INK_2}; font-size: .82rem; border-top: 1px solid {GRID};
           padding-top: .9rem; margin-top: 2.5rem; line-height: 1.6; }}
.footer a {{ color: {INK_2}; }}
div[data-testid="stMetric"] {{ background: {SURFACE}; }}
div[data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
.rtl {{ direction: rtl; unicode-bidi: isolate; }}
/* Phones: stat tiles two per row instead of one tall stack. */
@media (max-width: 640px) {{
  .block-container {{ padding-top: 3.2rem; }}
  .hero-number {{ font-size: 52px; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {{
    flex-direction: row !important; flex-wrap: wrap !important; gap: .6rem !important; }}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {{
    flex: 1 1 calc(50% - .3rem) !important; width: calc(50% - .3rem) !important;
    min-width: calc(50% - .3rem) !important; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _esc(text: object) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def page_intro(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-title'>{_esc(title)}</div><div class='page-sub'>{_esc(subtitle)}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str | None = None) -> None:
    html = f"<div class='section-title'>{_esc(title)}</div>"
    if subtitle:
        html += f"<div class='section-sub'>{_esc(subtitle)}</div>"
    st.markdown(html, unsafe_allow_html=True)


def hero(number: str, label: str, sub: str) -> None:
    """The page's single headline figure."""
    st.markdown(
        f"<div class='hero'><span class='hero-number'>{_esc(number)}</span>"
        f"<span class='hero-label'>{_esc(label)}</span></div>"
        f"<div class='hero-sub'>{_esc(sub)}</div>",
        unsafe_allow_html=True,
    )


def stat_tiles(tiles: list[tuple[str, str, str | None]]) -> None:
    """Row of bordered stat tiles: (label, value, help)."""
    cols = st.columns(len(tiles))
    for col, (label, value, help_text) in zip(cols, tiles):
        col.metric(label, value, help=help_text, border=True)


def legend(title: str, items: list[tuple[str, str, str]]) -> None:
    """items: (label, hex colour, 'dot' | 'line')."""
    parts = [f"<span class='title'>{_esc(title)}</span>"] if title else []
    for label, color, kind in items:
        parts.append(f"<span><span class='{kind}' style='background:{color}'></span>{_esc(label)}</span>")
    st.markdown(f"<div class='legend'>{''.join(parts)}</div>", unsafe_allow_html=True)


def ramp_legend(title: str, low: str, high: str, colors: tuple[str, ...]) -> None:
    gradient = ", ".join(colors)
    st.markdown(
        f"<div class='legend'><span class='title'>{_esc(title)}</span>"
        f"<span>{_esc(low)}<span class='ramp' style='background:linear-gradient(90deg,{gradient})'></span>"
        f"{_esc(high)}</span></div>",
        unsafe_allow_html=True,
    )


def map_deck(
    layers: list[pdk.Layer | None],
    *,
    lat: float,
    lon: float,
    zoom: float,
    tooltip: dict | None = None,
    height: int = 580,
    key: str | None = None,
    on_select: str = "ignore",
):
    """Dark basemap + layers. Keeping the view constant across reruns lets the
    map keep the visitor's pan/zoom when the data refreshes."""
    deck = pdk.Deck(
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_DARK,
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=0, bearing=0),
        layers=[layer for layer in layers if layer is not None],
        tooltip=tooltip or False,
    )
    kwargs = {"height": height}
    if key is not None:
        kwargs["key"] = key
    if on_select != "ignore":
        kwargs.update(on_select=on_select, selection_mode="single-object")
    return st.pydeck_chart(deck, **kwargs)


def tooltip_html(rows: list[tuple[str, str]], title: str | None = None) -> dict:
    """Build a deck.gl tooltip from (label, {field}) pairs."""
    body = "".join(
        f"<div><span style='color:{INK_2}'>{label}</span>&nbsp; {value}</div>" for label, value in rows
    )
    head = f"<div style='font-weight:650;font-size:14px;margin-bottom:4px'>{title}</div>" if title else ""
    return {
        "html": f"<div style='font-family:{FONT_STACK};font-size:13px;line-height:1.5'>{head}{body}</div>",
        "style": {"backgroundColor": SURFACE, "color": INK, "border": f"1px solid {GRID}",
                  "borderRadius": "8px", "padding": "8px 10px"},
    }


def hbar_chart(
    df: pd.DataFrame,
    *,
    label: str,
    value: str,
    value_title: str,
    tooltip: list[alt.Tooltip],
    keep_order: bool = False,
) -> None:
    """Ranked horizontal bars in the one-series colour.

    keep_order=True keeps the rows as given (e.g. a trailing "Other" row)."""
    if df.empty:
        st.caption("Nothing to chart yet.")
        return
    height = 28 * len(df) + 40
    chart = (
        alt.Chart(df)
        .mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=14)
        .encode(
            y=alt.Y(f"{label}:N", sort=df[label].tolist() if keep_order else "-x", title=None,
                    axis=alt.Axis(labelColor=INK, labelLimit=240, ticks=False, domain=False,
                                  labelPadding=8, labelFontSize=12)),
            x=alt.X(f"{value}:Q", title=value_title,
                    axis=alt.Axis(labelColor=INK_2, titleColor=INK_2, titleFontWeight="normal",
                                  gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                                  tickMinStep=1, format="~s")),
            tooltip=tooltip,
        )
        .properties(height=height)
        .configure(background="transparent", font=FONT_STACK)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def column_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    x_title: str,
    y_title: str,
    tooltip: list[alt.Tooltip],
    height: int = 220,
) -> None:
    """Vertical bars (e.g. departures per hour) in the one-series colour."""
    chart = (
        alt.Chart(df)
        .mark_bar(color=SERIES_1, cornerRadiusEnd=4, size=14)
        .encode(
            x=alt.X(f"{x}:O", title=x_title,
                    axis=alt.Axis(labelColor=INK_2, titleColor=INK_2, titleFontWeight="normal",
                                  labelAngle=0, domainColor=AXIS, tickColor=AXIS)),
            y=alt.Y(f"{y}:Q", title=y_title,
                    axis=alt.Axis(labelColor=INK_2, titleColor=INK_2, titleFontWeight="normal",
                                  gridColor=GRID, domain=False, ticks=False, tickMinStep=1, format="d")),
            tooltip=tooltip,
        )
        .properties(height=height)
        .configure(background="transparent", font=FONT_STACK)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, theme=None, width="stretch")


def footer() -> None:
    st.markdown(
        "<div class='footer'>"
        "Live positions and schedules from the "
        "<a href='https://open-bus-stride-api.hasadna.org.il/docs' target='_blank'>Open Bus Stride API</a> "
        "by <a href='https://www.hasadna.org.il/' target='_blank'>Hasadna (The Public Knowledge Workshop)</a>. "
        "Buses report their position about once a minute, so the map runs a minute or two behind the street. "
        "Route lines connect stops in order; they are not the exact streets driven."
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Backwards-compatible helper used by the scratch _maptest.py
# ---------------------------------------------------------------------------

def build_user_pin_layer(lat: float, lon: float, radius: int) -> pdk.Layer:
    return pdk.Layer(
        "ScatterplotLayer",
        data=[{"lat": lat, "lon": lon}],
        get_position="[lon, lat]",
        get_radius=radius,
        get_fill_color=[235, 98, 99, 200],
    )


def render_deck(layers, *, center_lat, center_lon, zoom=13, pitch=0, tooltip=None) -> None:
    map_deck(layers, lat=center_lat, lon=center_lon, zoom=zoom, tooltip=tooltip)
