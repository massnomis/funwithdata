"""Sky Radar: every Israeli flight in the air, live over Israel and worldwide.

Civil aircraft come live from adsb.lol, with a short trail behind each one. The feed
answers at most 250 NM (about 463 km) per point query and meters its calls (see adsb.py),
so a wider disc is covered with a lattice of 250 NM cells, refreshed one at a time,
nearest first. Anything not yet live, and out to the radius picked in settings, comes
from an OpenSky Network snapshot taken at most every 15 minutes. Military aircraft
worldwide come from adsb.lol. Israeli carriers are gold wherever they are. Routes
(origin and destination) come from adsbdb, and are cached and shared between visitors.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import logging
import threading
import time
from collections import Counter
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import adsb
import headline
import israel
import pandas as pd
import pydeck as pdk
import schedule
import site_polish
import streamlit as st
import streamlit.components.v1 as components
import trust
import world_feed

# Periodic freshness refresher: ensures world_aircraft.json is fetched when due
# and freshness.json is updated even without page views.
_freshness_thread_started = False
_freshness_lock = threading.Lock()


def _start_freshness_refresher() -> None:
    global _freshness_thread_started
    with _freshness_lock:
        if _freshness_thread_started:
            return
        _freshness_thread_started = True

    def _loop() -> None:
        import freshness

        while True:
            try:
                # Fetch world data if due (respects OpenSky 15-min limit)
                world_feed.ensure_fresh()
                # Load current world data to get its timestamp
                records, world_at = world_feed.load()
                world_dt = datetime.fromisoformat(world_at) if world_at else None
                if world_dt is not None and world_dt.tzinfo is None:
                    world_dt = world_dt.replace(tzinfo=UTC)
                freshness.publish(
                    world_dt or datetime.now(UTC),
                    "OpenSky snapshot",
                    20 * 60,
                )
            except Exception:
                pass
            time.sleep(300)  # 5 minutes

    threading.Thread(target=_loop, name="freshness-refresher", daemon=True).start()


_start_freshness_refresher()

DEFAULT_LAT, DEFAULT_LON = 31.5, 34.9  # centre of Israel
DEFAULT_RADIUS_NM = 250
MAX_RADIUS_NM = 2000  # the radius slider goes well above 250 km (~3,700 km)
LIVE_FEED_MAX_NM = 250  # adsb.lol only answers within 250 NM of a point
TRAIL_POINTS = 20
TZ = ZoneInfo("Asia/Jerusalem")
GOLD, INK, MUTED, RED = "#e6c36a", "#efefef", "#9c9c9c", "#eb6263"  # GOLD = theme primaryColor
GOLD_RGB = [230, 195, 106]
AIRLINE_NAMES = {
    "ELY": "El Al",
    "AIZ": "Arkia",
    "ISR": "Israir",
    "ERO": "Sun d'Or",
    "HFA": "Air Haifa",
    "AYT": "Ayit Aviation",
    "ICL": "Challenge Airlines",
}
NOTABLE_SQUAWKS = {
    "7500": "hijack",
    "7600": "radio failure",
    "7700": "general emergency",
    "7400": "lost control link",
    "7777": "military intercept",
}
COMPASS8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
VIEWS = {  # label: (latitude, longitude, zoom); the Israel view follows the live centre
    "🇮🇱 Israel": (DEFAULT_LAT, DEFAULT_LON, 6.2),
    # Zoom 4.4: ~93° of longitude on a desktop map, ~26° on a phone.
    # (3.4 spanned ~187° on desktop -- effectively the World view.)
    "🌍 Europe & ME": (42.0, 28.0, 4.4),
    "🌐 World": (25.0, 15.0, 1.2),
}
DEFAULT_VIEW = "🌍 Europe & ME"
KIND_LABELS = {
    "airline": "Airline",
    "cargo": "Cargo",
    "government": "Government",
    "private": "Private owner",
    "company": "Company",
    "unknown": "Unknown owner",
}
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
# "head" and "tip" are the finished hover/tap text (plain strings) so the map needs nothing else.
MAP_COLUMNS = ["lon", "lat", "angle", "head", "tip"]
TOOLTIP = {
    "html": "<b>{head}</b><br/>{tip}",
    "style": {
        "backgroundColor": "#191919",
        "color": INK,
        "fontSize": "12px",
        "lineHeight": "1.45",
        "border": "1px solid #303030",
        "borderRadius": "8px",
        "padding": "7px 10px",
        "maxWidth": "270px",
        "whiteSpace": "pre-line",
    },
}
# A plane pointing north, drawn here so the map needs no outside images.
PLANE_PATH = (
    "M12 2 L13.5 9 L22 14 L22 16 L13.5 13.5 L13.5 19 L16 21 L16 22.5 L12 21.5 L8 22.5 "
    "L8 21 L10.5 19 L10.5 13.5 L2 16 L2 14 L10.5 9 Z"
)

LIVE_HELP = (
    "LIVE: the position comes from adsb.lol. "
    "Last seen counts from when its tile was fetched; "
    "see the data time above."
)
SNAPSHOT_HELP = (
    "SNAPSHOT: the position comes from the OpenSky worldwide snapshot, up to 15 minutes old, "
    "so the plane has moved on since. Outside the live radius there is nothing fresher."
)
STATUS_HELP = (
    "Time confirmed: the Airports Authority has confirmed the expected time (the feed's word is FINAL; "
    "it does not mean the plane is on final approach). Time not confirmed: the expected time can still change. "
    "Landed / Departed: it has happened."
)

log = logging.getLogger("flight_radar")


def plane_icon(color: str) -> dict:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 24 24">'
        f'<path d="{PLANE_PATH}" fill="{color}" stroke="#0b0b0b" stroke-width="0.7"/></svg>'
    )
    url = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return {"url": url, "width": 64, "height": 64, "anchorX": 32, "anchorY": 32}


SNAPSHOT_GOLD = "#8a7a4a"  # muted gold: Israeli, but from the snapshot, not live
ICON_ISRAELI, ICON_LIVE, ICON_MILITARY = plane_icon(GOLD), plane_icon(INK), plane_icon(RED)
ICON_ISRAELI_SNAPSHOT = plane_icon(SNAPSHOT_GOLD)

CSS = """
<style>
/* Streamlit leaves the map's tooltip layer in the page flow, so tooltips land a map-height too high.
   Pinning the layer over the map puts them next to the pointer. */
.deck-widget-container{position:absolute !important;inset:0;width:100%;height:100%;pointer-events:none}
[data-testid='stDeckGlJsonChart'] div{overflow:visible !important}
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
.fr-tag[title], .fr-help {cursor: help;}
.fr-note {font-size: .78rem; color: #9c9c9c; margin: .4rem 0 .2rem; line-height: 1.5;}
.fr-note b {color: #efefef; font-weight: 600;}
.fr-hero a {color: #e6c36a;}
.fr-trust {font-size: .8rem; color: #b9b9b9; margin: .1rem 0 .5rem; line-height: 1.55;
          background: #191919; border: 1px solid #303030; border-radius: 10px; padding: 8px 12px;}
.fr-trust b {color: #efefef;}
.fr-coverage {font-size: .78rem; color: #9c9c9c; margin: .2rem 0 .8rem; line-height: 1.5;}
.fr-findcard {border: 1px solid #303030; border-radius: 12px; padding: .7rem .9rem; margin: .2rem 0 .8rem; font-size: .85rem; color: #efefef; line-height: 1.5;}
.fr-findrow {padding: .45rem 0; border-top: 1px solid #262626;}
.fr-findcard .fr-k {color: #9c9c9c;}
.fr-coverage b {color: #efefef;}
.fr-he {font-size: .55em; font-weight: 600; color: #9c9c9c; margin-left: .5rem;}
.fr-hero-he {color: #9c9c9c; margin: -.6rem 0 .9rem; text-align: right;}
.fr-degraded {font-size: .85rem; color: #f2c94c; background: #241d08; border: 1px solid #6b5510;
             border-radius: 10px; padding: 8px 12px; margin: .1rem 0 .6rem; line-height: 1.55;}
.fr-sr-only {position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
             overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0;}
button:focus-visible, a:focus-visible, input:focus-visible, [role="tab"]:focus-visible,
[role="switch"]:focus-visible {outline: 3px solid #e6c36a !important; outline-offset: 2px;}
@media (prefers-reduced-motion: reduce) {
  * {transition: none !important; animation: none !important;}
}
@media (max-width: 640px) {
  .fr-hero h1 {font-size: 1.7rem;}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {
    flex-direction: row !important; flex-wrap: wrap !important; gap: .5rem !important;}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
    flex: 1 1 calc(50% - .4rem) !important; width: calc(50% - .4rem) !important;
    min-width: calc(50% - .4rem) !important;}
  [data-testid="stSegmentedControl"] {width: 100%;}
  [data-testid="stSegmentedControl"] > div, [data-testid="stSegmentedControl"] [role="group"] {width: 100%;}
  [data-testid="stSegmentedControl"] button {flex: 1 1 0; min-width: 0; min-height: 44px;
    padding-left: 4px; padding-right: 4px; font-size: .78rem; white-space: nowrap;}
  [data-testid="stTabs"] button[role="tab"] {min-height: 44px;}
  [data-testid="stToggle"] label {min-height: 44px; align-items: center;}
  /* 16px stops iOS Safari zooming the page when the Find box is tapped. */
  [data-testid="stTextInput"] input {font-size: 16px; min-height: 44px;}
  /* Tiny tap targets (GCP phone sweep 2026-12-31, measured at 390px): help
     icons were 16x16, slider value boxes 129x16, toggle inputs 13x13 and the
     map zoom buttons 29x29. Enlarge the actual boxes; verified by injecting
     this CSS into the live page and re-measuring (no target under 24px,
     no sideways scroll). */
  [data-testid="stTooltipIcon"] button {min-width: 32px !important; min-height: 32px !important;
    padding: 8px !important; box-sizing: border-box;}
  [data-testid="stSlider"] input {min-height: 28px !important; font-size: 16px;}
  [data-testid="stNumberInputField"] {min-height: 44px !important; font-size: 16px;}
  [data-testid="stNumberInputContainer"] {min-height: 44px;}
  [data-testid="stCheckbox"] input {width: 24px !important; height: 24px !important;}
  .mapboxgl-ctrl-group button {width: 44px !important; height: 44px !important;}
  [data-testid="stDeckGlJsonChart"] .mapboxgl-ctrl-attrib-button {width: 32px !important;
    height: 32px !important;}
  [data-testid="stMarkdownContainer"] a {display: inline-block; padding: 4px 0;}
}
</style>
"""


@st.cache_resource
def route_cache() -> adsb.RouteCache:
    return adsb.RouteCache()


@st.cache_resource
def live_feed() -> adsb.LiveFeed:
    return adsb.LiveFeed()


@st.cache_resource
def military_cache() -> adsb.PacedCache:
    return adsb.PacedCache()


@st.cache_data(ttl=60, show_spinner=False)
def world_aircraft() -> tuple[list[dict], str | None]:
    world_feed.refresh_in_background(log.info)  # fetches only when the snapshot is due
    return world_feed.load()


@st.cache_data(ttl=600, show_spinner=False)
def registry() -> dict[str, dict]:
    """The Israeli 4X- registry (owner, model), shared with the planes app."""
    return israel.load_registry()


def add_routes(df: pd.DataFrame, routes: dict[str, dict]) -> pd.DataFrame:
    """Adds the route columns and an ``is_il`` flag (Israeli carrier) to every aircraft."""
    df = df.copy()
    found = [routes.get(c) or {} for c in df["flight"]]
    for column in ROUTE_COLUMNS:
        fallback = "---" if column in ("From", "To") else None
        df[column] = [row.get(column, fallback) for row in found]
    flags = [
        adsb.aircraft_flags(h, r, c, k or "")
        for h, r, c, k in zip(
            df["hex"], df["r"].fillna(""), df["flight"], df["airline_country"], strict=True
        )
    ]
    # is_il matches Sky over Israel: 4X- tail, Israeli ICAO hex, or an Israeli airline callsign.
    # is_airline is the narrower "this is El Al / Arkia / Israir / Sun d'Or / Air Haifa" flag.
    df["is_il"] = [flag[0] for flag in flags]
    df["is_airline"] = [flag[1] for flag in flags]
    # Owner and model from the Israeli registry, and why an aircraft counts as Israeli:
    # the same rules and the same registry file the planes app uses (sky/israel.py).
    entries = [registry().get(str(h).lower()) or {} for h in df["hex"]]
    df["Owner"] = [e.get("owner") or "" for e in entries]
    df["Model"] = [e.get("model") or "" for e in entries]
    df["Why"] = [
        israel.israeli_reason(
            str(h),
            str(r or ""),
            str(c[:3]).upper() if c and c[:3].isalpha() else "",
            bool(e),
        )
        or ("Israeli airline" if il else "")
        for il, h, r, c, e in zip(
            df["is_il"],
            df["hex"],
            df["r"].fillna(""),
            df["flight"].fillna(""),
            entries,
            strict=True,
        )
    ]
    return df


def decorate(df: pd.DataFrame) -> pd.DataFrame:
    """Display columns: airline name, route text, altitude and speed text, icon angle, progress."""
    df = df.copy()
    df["Airline"] = [
        a or (AIRLINE_NAMES.get(c[:3].upper(), "") if il else "")
        for a, c, il in zip(df["Airline"].fillna(""), df["flight"], df["is_airline"], strict=True)
    ]
    df["Route"] = [
        f"{f} → {t}" if f != "---" else "" for f, t in zip(df["From"], df["To"], strict=True)
    ]
    df["alt_text"] = [
        "on ground" if g else f"{int(a):,} ft"
        for a, g in zip(df["alt_baro"], df["on_ground"], strict=True)
    ]
    df["gs_text"] = [f"{int(s)} kt" for s in df["gs"]]
    df["angle"] = (360 - df["track"]) % 360  # deck.gl turns icons anticlockwise
    df["progress"] = pd.to_numeric(
        [
            round(100 * adsb.route_progress(fa, fo, ta, to, la, lo))
            if pd.notna(fa) and pd.notna(ta)
            else None
            for fa, fo, ta, to, la, lo in zip(
                df["From_lat"],
                df["From_lon"],
                df["To_lat"],
                df["To_lon"],
                df["lat"],
                df["lon"],
                strict=True,
            )
        ],
        errors="coerce",
    )
    # Proximity to Ben Gurion, the TLV phase and minutes-to-land, as on the planes dashboard.
    dists = [
        adsb.distance_nm(la, lo, *adsb.TLV) for la, lo in zip(df["lat"], df["lon"], strict=True)
    ]
    df["dist_tlv"] = dists
    baro = pd.to_numeric(df["baro_rate"], errors="coerce").fillna(0)
    phases = [
        israel.phase(d, a, b, g)
        for d, a, b, g in zip(dists, df["alt_baro"], baro, df["on_ground"], strict=True)
    ]
    df["phase_il"] = phases
    df["eta_min"] = [
        israel.eta_minutes(d, s) if p == "Inbound TLV" else None
        for d, s, p in zip(dists, df["gs"], phases, strict=True)
    ]
    return df


def _val(row: dict, key: str):
    """A row value, or None when it is missing or NaN."""
    v = row.get(key)
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else v


def seen_text(seen, snapshot_age_s: float = 0.0) -> str:
    """A position's age in words: its own adsb.lol age plus the age of the
    snapshot tile it came from. A 2 s old report inside a 140 s old tile
    reads as ~142 s, never as 2 s."""
    total = max(0.0, float(seen) + max(0.0, float(snapshot_age_s or 0.0)))
    return "just now" if total < 3 else f"{round(total)} s ago"


def tile_age(row: dict, oldest_tile_at, now_ts: float) -> float:
    """How old one live position is: the fetch time of the tile it came from, stamped on
    its record, or the view's oldest tile when the record has none. 0 when unknown."""
    at = row.get("tile_fetched_at")
    if at is None or (not isinstance(at, str) and pd.isna(at)):
        at = oldest_tile_at
    if not at:
        return 0.0
    return max(0.0, now_ts - float(at))


def live_delayed(live: dict, now_ts: float) -> bool:
    """True when the newest served live tile is past trust.LIVE_STALE_S. One fresh tile
    keeps the page Live; a late cell is still reported by live_status."""
    newest = live.get("fetched_at") or live.get("oldest_fetched_at")
    return bool(newest and now_ts - float(newest) > trust.LIVE_STALE_S)


def live_status(live: dict, paused: bool, now_ts: float, now_clock: str) -> tuple[str, str]:
    """The feed status dot and wording. "Live" only while the oldest served
    tile is fresh; past trust.LIVE_STALE_S it reads delayed and the dot is red."""
    updated = (
        datetime.fromtimestamp(live["fetched_at"], TZ).strftime("%H:%M:%S")
        if live.get("fetched_at")
        else now_clock
    )
    oldest = live.get("oldest_fetched_at")
    delayed = live_delayed(live, now_ts)
    if delayed:
        dot = "<span class='fr-dot down' aria-hidden='true'></span>"
        state = "Delayed — last good data"
    else:
        dot = "<span class='fr-dot' aria-hidden='true'></span>"
        state = "Paused — showing the last update" if paused else "Live"
    if live.get("cells_total", 0) > 1:
        state += f" · {live['cells_live']}/{live['cells_total']} live tiles"
    if live.get("stale_cells"):
        state += f" · {live['stale_cells']} tiles over 2½ min old"
    state += f" · updated {updated}"
    if oldest and (
        delayed or (live.get("fetched_at") and live["fetched_at"] - oldest > 300)
    ):
        oldest_clock = datetime.fromtimestamp(oldest, TZ).strftime("%H:%M:%S")
        state += f" (oldest tile {oldest_clock})"
    return dot, state


def tip_text(row: dict, snapshot_clock: str = "", snapshot_age_s: float = 0.0) -> tuple[str, str]:
    """Everything known about one aircraft, as the hover/tap text on the map: a heading and a body.

    pydeck shows column values as plain text (it escapes HTML), so these are plain strings; the tooltip
    template adds the bold heading and the body keeps its line breaks (white-space: pre-line).

    Live aircraft carry registration, type, vertical rate, squawk and last-seen age. Rows from the
    worldwide snapshot do not (OpenSky gives position, speed and heading only), so those lines are left out
    and the footer says so."""
    e = str
    flight = _val(row, "flight") or _val(row, "r") or "Unidentified aircraft"
    key = schedule.split_callsign(str(flight))
    head = f"{key[0]} {key[1]} · {flight}" if key else str(flight)
    lines = []
    airline = _val(row, "Airline")
    lines.append(e(airline) if airline else "Airline not known")
    reg_type = " · ".join(e(str(v)) for v in (_val(row, "r"), _val(row, "t")) if v)
    if reg_type:
        lines.append(reg_type)
    owner, model = _val(row, "Owner"), _val(row, "Model")
    if owner:
        lines.append(f"Owner: {owner}" + (f" · {model}" if model else ""))
    why = _val(row, "Why")
    if why:
        lines.append(f"Israeli: {why}")
    if _val(row, "From") not in (None, "---"):
        o = _val(row, "From_City") or _val(row, "From")
        d = _val(row, "To_City") or _val(row, "To")
        lines.append(f"{e(str(o))} ({e(str(row['From']))}) → {e(str(d))} ({e(str(row['To']))})")
    else:
        lines.append("Route not known")
    on_ground = bool(row.get("on_ground"))
    track = _val(row, "track") or 0
    lines.append(
        f"{e(str(row.get('alt_text', '')))} · {e(str(row.get('gs_text', '')))} · "
        f"heading {round(track) % 360}° {COMPASS8[round(track / 45) % 8]}"
    )
    rate = _val(row, "baro_rate")
    rate = _val(row, "geom_rate") if rate is None else rate
    if not on_ground and rate is not None:
        rate = float(rate)
        word = "climbing" if rate > 100 else "descending" if rate < -100 else "level flight"
        lines.append(f"{word} {abs(round(rate)):,} ft/min" if word != "level flight" else word)
    nm = adsb.distance_nm(row["lat"], row["lon"], *adsb.TLV)
    lines.append(israel.where_text(nm, israel.bearing_deg(israel.TLV, (row["lat"], row["lon"]))))
    squawk = str(_val(row, "squawk") or "")
    if squawk in NOTABLE_SQUAWKS:
        lines.append(f"Squawk {squawk}: {NOTABLE_SQUAWKS[squawk]}")
    if row.get("world"):
        lines.append(
            f"Source: OpenSky Network snapshot. Snapshot taken {snapshot_clock} Israel time, not live; the plane has moved since. "
            "Registration, type and vertical rate are not in it."
        )
    else:
        seen = _val(row, "seen_pos")
        if seen is None:
            seen = _val(row, "seen")
        if seen is not None:
            lines.append(
                f"Last seen {seen_text(seen, snapshot_age_s)}"
                " · Source: adsb.lol live positions"
            )
    return head, "\n".join(lines)


def airport_pins(df: pd.DataFrame) -> pd.DataFrame:
    """Ben Gurion plus the origin and destination airports of Israeli flights, for the map."""
    pins = {"TLV": (adsb.TLV[1], adsb.TLV[0], "Ben Gurion Airport")}
    for side in ("From", "To"):
        sub = df[df["is_il"] & df[f"{side}_lat"].notna()]
        for code, name, la, lo in zip(
            sub[side], sub[f"{side}_Name"], sub[f"{side}_lat"], sub[f"{side}_lon"], strict=True
        ):
            pins.setdefault(code, (lo, la, name))
    return pd.DataFrame(
        [
            {"lon": lo, "lat": la, "head": str(name), "tip": f"Airport {code}"}
            for code, (lo, la, name) in pins.items()
        ]
    )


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


def base_deck(
    layers: list, lat: float, lon: float, zoom: float, as_of: str = ""
) -> pdk.Deck:
    # The description is the data-as-of clock: it changes every refresh, so
    # the deck spec always differs and the frontend repaints -- even when
    # the feed is frozen and the layer data is identical (a map hidden in
    # an inactive tab can otherwise return blank grey until reload).
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
        map_style=None,  # Streamlit then draws its own basemap in the theme's dark style
        tooltip=TOOLTIP,
        description=f"Sky Radar map, data as of {as_of}" if as_of else None,
    )


def civil_map(
    df: pd.DataFrame,
    trails: dict,
    view: tuple[float, float, float],
    centre: tuple[float, float],
    radius_nm: int,
    show_routes: bool,
    as_of: str = "",
) -> pdk.Deck:
    # Stable layer ids: without them pydeck mints a random UUID per
    # construction and every refresh recreates all layers from scratch
    # instead of updating them in place.
    # Live aircraft and Israeli carriers get plane icons; the rest of the world, small dots.
    planes = df[~df["world"] | df["is_il"]]
    dots = df[df["world"] & ~df["is_il"]]
    layers = [
        pdk.Layer(  # the edge of the live feed
            "ScatterplotLayer",
            id="live-range",
            data=[{"p": [centre[1], centre[0]]}],
            get_position="p",
            get_radius=radius_nm * 1852,
            filled=False,
            stroked=True,
            get_line_color=[*GOLD_RGB, 255],
            line_width_min_pixels=1,
        ),
        pdk.Layer(
            "PathLayer",
            id="trails",
            data=[{"path": t} for t in trails.values() if len(t) > 1],
            get_path="path",
            get_color=[120, 200, 255, 255],
            width_min_pixels=2,
        ),
    ]
    if show_routes:
        routes = [
            {
                "path": adsb.great_circle(r.From_lat, r.From_lon, r.To_lat, r.To_lon),
                # Meaning-carrying translucency, labelled in the legend:
                # Israeli routes solid gold, non-Israeli routes a fainter
                # backdrop. Nothing else on the map is half-shaded.
                "color": [*GOLD_RGB, 255] if r.is_il else [150, 160, 190, 45],
            }
            for r in df.itertuples()
            if pd.notna(r.From_lat) and pd.notna(r.To_lat)
        ]
        layers.append(
            pdk.Layer(
                "PathLayer", id="routes", data=routes, get_path="path",
                get_color="color", width_min_pixels=1,
            )
        )
    if not dots.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="world-dots",
                data=dots[MAP_COLUMNS],
                get_position="[lon, lat]",
                get_fill_color=[140, 155, 185, 255],
                get_radius=3000,
                radius_min_pixels=1.2,
                radius_max_pixels=3.5,
                pickable=True,
            )
        )
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="airports",
            data=airport_pins(df),
            get_position="[lon, lat]",
            get_fill_color=[*GOLD_RGB, 255],
            get_line_color=[*GOLD_RGB, 255],
            stroked=True,
            line_width_min_pixels=2,
            get_radius=6000,
            radius_min_pixels=5,
            radius_max_pixels=9,
            pickable=True,
        )
    )
    layers.append(
        pdk.Layer(
            "IconLayer",
            id="planes",
            data=planes[MAP_COLUMNS].assign(
                icon_data=[
                    ICON_ISRAELI_SNAPSHOT if (il and world) else ICON_ISRAELI if il else ICON_LIVE
                    for il, world in zip(planes["is_il"], planes["world"], strict=True)
                ],
                size=[
                    20 if (il and world) else 26 if il else 18
                    for il, world in zip(planes["is_il"], planes["world"], strict=True)
                ],
            ),
            get_icon="icon_data",
            get_position="[lon, lat]",
            get_size="size",
            get_angle="angle",
            pickable=True,
        )
    )
    return base_deck(layers, *view, as_of=as_of)


def military_map(df: pd.DataFrame, lat: float, lon: float) -> pdk.Deck:
    df = df.assign(
        Airline="Military aircraft",
        alt_text=[
            f"{int(a):,} ft" if not g else "on ground"
            for a, g in zip(df["alt_baro"], df["on_ground"], strict=True)
        ],
        gs_text=[f"{int(s)} kt" for s in df["gs"]],
        From="---",
        world=False,
    )
    df = df.assign(
        icon_data=[ICON_MILITARY] * len(df),
        angle=(360 - df["track"]) % 360,
        head=[tip_text(r)[0] for r in df.to_dict("records")],
        tip=[tip_text(r)[1] for r in df.to_dict("records")],
    )
    layer = pdk.Layer(
        "IconLayer",
        id="military",
        data=df[[*MAP_COLUMNS, "icon_data"]],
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


def card_html(r, delayed: bool = False) -> str:
    e = html.escape
    known = r.From != "---"
    pct = None if pd.isna(r.progress) else int(r.progress)
    if r.world:
        tag = f'<span class="fr-tag" title="{html.escape(SNAPSHOT_HELP)}">SNAPSHOT</span>'
    elif delayed:
        # Late live tiles are not "Live": no LIVE badge until they are fresh again.
        tag = ""
    else:
        tag = f'<span class="fr-tag live" title="{html.escape(LIVE_HELP)}">LIVE</span>'
    start = (
        f"<div><b>{e(r.From)}</b><small>{e(r.From_City or '')}</small></div>"
        if known
        else "<div><b>—</b></div>"
    )
    end = (
        f"<div class='end'><b>{e(r.To)}</b><small>{e(r.To_City or '')}</small></div>"
        if known
        else "<div class='end'><b>—</b></div>"
    )
    if r.on_ground and pct is not None and pct >= 90:
        progress = "Landed"
    elif r.on_ground and pct is not None and pct <= 10:
        progress = "On the ground, not yet departed"
    elif r.on_ground:
        progress = "On the ground"
    else:
        progress = f"{pct}% of the way" if pct is not None else "route not known"
    extra = ""
    eta = trust.eta_text(getattr(r, "eta_min", None), bool(r.world))
    if eta:
        extra += f" · {eta}"
    owner = getattr(r, "Owner", "")
    if owner:
        extra += f" · {e(owner)}"
    return (
        "<div class='fr-card'>"
        f"<div class='fr-top'><span class='fr-flight'>{e(r.flight)}</span>"
        f"<span class='fr-air'>{e(r.Airline)}</span>{tag}</div>"
        f"<div class='fr-route'>{start}<div class='fr-plane'>✈</div>{end}</div>"
        f"<div class='fr-bar'><div style='width:{pct or 0}%'></div></div>"
        f"<div class='fr-meta'>{progress} · {e(r.alt_text)} · {e(r.gs_text)}{extra}</div>"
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
        rows.append(
            {
                "Flight": r.flight,
                "Route": f"{r.From} → {r.To}",
                "Scheduled": leg["scheduled"].strftime("%H:%M"),
                "Expected": leg["expected"].strftime("%H:%M") if pd.notna(leg["expected"]) else "",
                "Delay (min)": delay,
                "Status": leg["status"],
                "Terminal": leg["terminal"],
            }
        )
    if not rows:
        st.caption(
            "No Israeli flight in the air matches a scheduled leg in the Airports Authority table."
        )
        return
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Delay (min)": st.column_config.NumberColumn(
                format="%+d",
                help="Expected time minus scheduled time, both from the Israel Airports "
                "Authority flight table (data.gov.il). Blank means the table gives no expected "
                "time for this leg, so the delay is UNKNOWN.",
            ),
            "Status": st.column_config.TextColumn(help=STATUS_HELP),
        },
    )
    st.caption(
        "Israel time, matched by flight number. Source: Israel Airports Authority, data.gov.il. "
        "Delay = expected time minus scheduled time from the same table; a blank delay is UNKNOWN. "
        "The table's own last-update time is not read from the feed here, so it is UNKNOWN too."
    )
    st.markdown(f"[Open the Airports Authority flight table on data.gov.il ↗]({trust.IAA_BOARD_URL})")


def board_tab(table: pd.DataFrame | None, now: datetime) -> None:
    """Ben Gurion-style board: arrivals and departures around now, from the Airports Authority table."""
    if table is None:
        st.warning(
            "The Airports Authority table is not reachable right now. Try again in a few minutes."
        )
        return
    board = schedule.board(table, now)
    if board.empty:
        st.info("No flights in the table for this time window.")
        return
    which = st.radio("Show", ["All", "Arrivals", "Departures"], horizontal=True, key="board_which")
    if which != "All":
        board = board[board["direction"] == ("A" if which == "Arrivals" else "D")]
    view = pd.DataFrame(
        {
            "Time": board["scheduled"].dt.strftime("%a %H:%M"),
            "Expected": board["expected"].dt.strftime("%H:%M").fillna(""),
            "": board["direction"].map({"A": "Arrival", "D": "Departure"}),
            "Flight": board["airline"] + " " + board["number"],
            "Airline": board["operator"].str.title(),
            "Other airport": board["other_city"].str.title() + " (" + board["other_iata"] + ")",
            "Status": board["status"],
            "Terminal": board["terminal"],
        }
    )
    st.dataframe(
        view,
        hide_index=True,
        height=520,
        width="stretch",
        column_config={"Status": st.column_config.TextColumn(help=STATUS_HELP)},
    )
    st.caption(trust.BOARD_CAPTION)
    st.markdown(f"[Open the Airports Authority flight table on data.gov.il ↗]({trust.IAA_BOARD_URL})")


def inbound_israeli(df: pd.DataFrame) -> pd.DataFrame:
    """Israeli airline flights in the air whose destination is Ben Gurion, at any distance.

    The one definition behind both the KPI and the list header."""
    return df[df["is_airline"] & ~df["on_ground"] & (df["To"] == "TLV")]


def israeli_flights(df: pd.DataFrame, delayed: bool = False) -> None:
    il = df[df["is_il"]]
    if il.empty:
        st.info("No Israeli flights in view right now.")
        return
    air = il[~il["on_ground"]]
    groups = [
        ("Inbound to Ben Gurion", inbound_israeli(df).sort_values("progress", ascending=False)),
        (
            "Outbound from Ben Gurion",
            air[(air["From"] == "TLV") & (air["To"] != "TLV")].sort_values("progress"),
        ),
        (
            "Other routes",
            air[(air["From"] != "TLV") & (air["To"] != "TLV") & (air["From"] != "---")],
        ),
        ("Route not known", air[air["From"] == "---"]),
        ("On the ground (landed or about to leave)", il[il["on_ground"]]),
    ]
    for title, rows in groups:
        if rows.empty:
            continue
        cards = "".join(card_html(r, delayed) for r in rows.itertuples())
        st.markdown(
            f"<div class='fr-section'>{title} · {len(rows)}</div><div class='fr-grid'>{cards}</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        f"<div class='fr-note'><b>LIVE</b>: {html.escape(LIVE_HELP.split(': ', 1)[1])} "
        f"<b>SNAPSHOT</b>: {html.escape(SNAPSHOT_HELP.split(': ', 1)[1])}</div>",
        unsafe_allow_html=True,
    )


def band_counts(df: pd.DataFrame) -> pd.Series:
    counts = Counter(
        israel.altitude_band(a, g) for a, g in zip(df["alt_baro"], df["on_ground"], strict=True)
    )
    return pd.Series([counts.get(b, 0) for b in israel.BANDS], index=israel.BANDS, name="aircraft")


def operator_counts(df: pd.DataFrame) -> pd.Series:
    """Israeli aircraft in view by airline or registered owner (the planes dashboard's operator)."""
    il = df[df["is_il"]]
    labels = [a or o for a, o in zip(il["Airline"].fillna(""), il["Owner"].fillna(""), strict=True)]
    counts = Counter(label for label in labels if label)
    if not counts:
        return pd.Series(dtype="int64", name="aircraft")
    return pd.Series(dict(counts.most_common()), name="aircraft")


def all_aircraft(df: pd.DataFrame, listed: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            "<div class='fr-section'>All aircraft by altitude</div>", unsafe_allow_html=True
        )
        st.bar_chart(band_counts(df), height=220)
    with col2:
        st.markdown(
            "<div class='fr-section'>Israeli aircraft by operator</div>", unsafe_allow_html=True
        )
        ops = operator_counts(df)
        if ops.empty:
            st.caption("No Israeli operator in view.")
        else:
            st.bar_chart(ops.head(12), height=220)
    table = listed.assign(Seen=listed["world"].map({False: "live", True: "snapshot"}))
    table = table.sort_values(["is_il", "world", "flight"], ascending=[False, True, True])
    sort_by = st.selectbox(
        "Sort by",
        ["Israeli first", "Airline", "Owner", "Altitude", "Speed", "Progress", "Flight"],
        key="all_sort",
    )
    if sort_by == "Airline":
        table = table.sort_values(["Airline", "flight"], ascending=[True, True])
    elif sort_by == "Owner":
        table = table.sort_values(["Owner", "flight"], ascending=[True, True])
    elif sort_by == "Altitude":
        table = table.sort_values("alt_baro", ascending=False)
    elif sort_by == "Speed":
        table = table.sort_values("gs", ascending=False)
    elif sort_by == "Progress":
        table = table.sort_values("progress", ascending=False)
    elif sort_by == "Flight":
        table = table.sort_values("flight", ascending=True)
    total_rows = len(table)
    table = table.head(500)  # the fragment redraws every refresh; cap the payload
    st.caption(
        f"{total_rows:,} aircraft"
        + (f" — showing the first 500; search to narrow it down" if total_rows > 500 else "")
    )
    st.dataframe(
        table[
            [
                "flight",
                "Airline",
                "Route",
                "Owner",
                "Model",
                "Why",
                "alt_baro",
                "gs",
                "track",
                "progress",
                "Seen",
                "Last seen",
                "Source",
            ]
        ],
        column_config={
            "flight": st.column_config.TextColumn("Flight"),
            "Airline": st.column_config.TextColumn("Airline"),
            "Route": st.column_config.TextColumn("Route"),
            "Owner": st.column_config.TextColumn("Owner"),
            "Model": st.column_config.TextColumn("Model"),
            "Why": st.column_config.TextColumn("Why Israeli"),
            "alt_baro": st.column_config.NumberColumn("Altitude", format="%d ft"),
            "gs": st.column_config.NumberColumn("Speed", format="%d kt"),
            "track": st.column_config.NumberColumn("Heading", format="%d°"),
            "progress": st.column_config.ProgressColumn(
                "Progress", min_value=0, max_value=100, format="%d%%"
            ),
            "Seen": st.column_config.TextColumn("Seen"),
            "Last seen": st.column_config.TextColumn("Last seen"),
            "Source": st.column_config.TextColumn("Source"),
        },
        hide_index=True,
        height=560,
        width="stretch",
    )


def fleets_tab(df: pd.DataFrame) -> None:
    """Israeli 4X- aircraft grouped into fleets by owner: airlines, cargo, companies, private owners."""
    reg = registry()
    if not reg:
        st.info("The Israeli aircraft registry isn't available right now.")
        return
    fleets = israel.fleets(reg)
    now_hex = {str(h).lower() for h in df["hex"]}
    alt_of = {str(h).lower(): a for h, a in zip(df["hex"], df["alt_text"], strict=True)}
    rows = []
    for f in fleets:
        seen = [h for h in f["hexes"] if h in now_hex]
        kinds = ", ".join(f["types"][:5]) + ("…" if len(f["types"]) > 5 else "")
        rows.append(
            {
                "Fleet": f["label"],
                "Kind": KIND_LABELS.get(f["kind"], f["kind"]),
                "Aircraft": f["count"],
                "In view now": len(seen),
                "Types": kinds,
                "_key": f["key"],
            }
        )
    frame = (
        pd.DataFrame(rows)
        if rows
        else pd.DataFrame(columns=["Fleet", "Kind", "Aircraft", "In view now", "Types", "_key"])
    )
    col1, col2 = st.columns(2)
    with col1:
        sort_by = st.selectbox("Sort by", ["Fleet size", "Name", "Kind"], key="fleet_sort")
    with col2:
        kind = st.selectbox("Owner kind", ["All", *KIND_LABELS.values()], key="fleet_kind")
    if kind != "All" and not frame.empty:
        frame = frame[frame["Kind"] == kind]
    if sort_by == "Name":
        frame = frame.sort_values("Fleet", key=lambda s: s.str.lower())
    elif sort_by == "Kind":
        frame = frame.sort_values(["Kind", "Aircraft", "Fleet"], ascending=[True, False, True])
    else:
        frame = frame.sort_values(["Aircraft", "Fleet"], ascending=[False, True])
    st.caption(
        f"{len(frame)} owners, {int(frame['Aircraft'].sum()) if len(frame) else 0} aircraft. "
        "Click a row to see that fleet. Owners: ADS-B Exchange, airport-data.com."
    )
    event = st.dataframe(
        frame[["Fleet", "Kind", "Aircraft", "In view now", "Types"]],
        hide_index=True,
        width="stretch",
        height=400,
        on_select="rerun",
        selection_mode="single-row",
        key="fleet_table",
    )
    chosen = None
    selection = getattr(event, "selection", None)
    if selection and selection.get("rows"):
        chosen = frame.iloc[selection["rows"][0]]["_key"]
    if chosen is None and not frame.empty:
        chosen = frame.iloc[0]["_key"]  # show the biggest fleet until a row is picked
    fleet = next((f for f in fleets if f["key"] == chosen), None)
    if fleet is None:
        return
    st.markdown(
        f"<div class='fr-section'>{html.escape(fleet['label'])} · {fleet['count']} aircraft</div>",
        unsafe_allow_html=True,
    )
    detail = pd.DataFrame(
        [
            {
                "Registration": reg[h].get("reg") or "",
                "Type": reg[h].get("type") or "",
                "Model": reg[h].get("model") or "",
                "Hex": h,
                "In view now": alt_of.get(h, ""),
                "Built": reg[h].get("year") or "",
            }
            for h in sorted(
                fleet["hexes"],
                key=lambda h: (reg[h].get("type") or "", reg[h].get("reg") or ""),
            )
        ]
    )
    st.dataframe(detail, hide_index=True, width="stretch", height=360)


def military(show_military: bool, lat: float, lon: float) -> None:
    if not show_military:
        st.caption("Military aircraft are turned off in the settings (sidebar).")
        return
    records = military_cache().get(adsb.military)
    mil = adsb.aircraft_frame(records or [])
    if records is None:
        st.warning("The military feed is not responding. Retrying on the next refresh.")
        return
    if mil.empty:
        st.info("No military aircraft reported right now.")
        return
    st.caption(f"{len(mil)} military aircraft worldwide, from adsb.lol")
    st.pydeck_chart(military_map(mil, lat, lon), height=520, key="fr_military_map")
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


def find_card(listed: pd.DataFrame, query: str) -> None:
    """Result card for the Find box: matches from the aircraft already held, with age and source.

    Nothing is fetched to search: the box filters the rows on screen (live disc plus, when it is on,
    the worldwide snapshot)."""
    q = html.escape(query.strip())
    if listed.empty:
        st.markdown(
            "<div class='fr-findcard'><b>No match for \u201c" + q + "\u201d</b> in the aircraft held right now. "
            "The search reads only what is already loaded (the live disc and, when it is on, the worldwide "
            "snapshot); it does not query any service.</div>",
            unsafe_allow_html=True,
        )
        return
    rows = []
    for _, r in listed.head(5).iterrows():
        flight = _val(r, "flight") or _val(r, "r") or "Unidentified aircraft"
        airline = _val(r, "Airline")
        head = f"<b>{html.escape(str(flight))}</b>" + (
            " \u00b7 " + html.escape(str(airline)) if airline else ""
        )
        rows.append(
            f"<div class='fr-findrow'>{head}"
            f"<br><span class='fr-k'>Registration</span> {html.escape(str(_val(r, 'r') or 'not known'))}"
            f" \u00b7 <span class='fr-k'>Type</span> {html.escape(str(_val(r, 't') or 'not known'))}"
            f" \u00b7 <span class='fr-k'>Altitude</span> {html.escape(str(r.get('alt_text', '')))}"
            f" \u00b7 <span class='fr-k'>Speed</span> {html.escape(str(r.get('gs_text', '')))}"
            f"<br><span class='fr-k'>Last seen</span> {html.escape(str(r.get('Last seen', '')))}"
            f" \u00b7 <span class='fr-k'>Source</span> {html.escape(str(r.get('Source', '')))}"
            + (
                f"<br><a href='{html.escape(trust.flight_url(str(flight)), quote=True)}'>"
                f"Link to {html.escape(str(flight))} \u00b7 קישור לטיסה</a>"
                if _val(r, "flight")
                else ""
            )
            + "</div>"
        )
    more = (
        f"<div class='fr-k'>Showing the first 5 of {len(listed)} matches; the table below has them all.</div>"
        if len(listed) > 5
        else ""
    )
    n = len(listed)
    st.markdown(
        "<div class='fr-findcard'>"
        f"<div class='fr-k'>Result card \u00b7 find \u201c{q}\u201d \u00b7 {n} match{'es' if n != 1 else ''} in the aircraft held now</div>"
        + "".join(rows)
        + more
        + "<div class='fr-k'>Source: adsb.lol live positions (OpenSky Network snapshot for rows not yet live) "
        "\u00b7 Updated/data as of: the fetch shown in the status line above "
        "\u00b7 Coverage: the live disc around the centre plus, when on, the worldwide snapshot "
        "\u00b7 Caveat: volunteer ADS-B receivers, one position per aircraft, not a track history; not for navigation.</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def map_text_rows(listed: pd.DataFrame) -> pd.DataFrame:
    """The flights drawn on the Live map, as plain text rows.

    The map is a canvas: hover/tap text is the only per-flight detail on
    that tab, which a keyboard or screen-reader visitor cannot reach.
    These rows are the same listed flights (same Find / Israeli-only
    filter) with callsign, route, altitude, speed, position age and
    source, Israeli flights first. The All aircraft tab keeps the
    wider sortable table; this is the map's own text alternative.
    """
    columns = ["Flight", "Airline", "Route", "Altitude", "Speed", "Position age", "Source"]
    needed = ["flight", "Airline", "Route", "alt_text", "gs_text", "Last seen", "Source", "is_il"]
    if listed.empty or any(c not in listed for c in needed):
        return pd.DataFrame(columns=columns)
    rows = listed.sort_values(["is_il", "flight"], ascending=[False, True])
    return rows[needed].rename(
        columns={
            "flight": "Flight",
            "alt_text": "Altitude",
            "gs_text": "Speed",
            "Last seen": "Position age",
        }
    )[columns]


def live_view(
    lat: float,
    lon: float,
    radius_nm: int,
    view_name: str,
    show_world: bool,
    only_israeli: bool,
    show_routes: bool,
    show_military: bool,
    find: str,
    paused: bool = False,
) -> None:
    """Redrawn on every refresh by the fragment below, not by the whole page."""
    records, live = live_feed().within(lat, lon, radius_nm)
    world, world_at = world_aircraft() if show_world else ([], None)
    live_hexes = {r.get("hex") for r in records or []}
    # Live cells cover the radius only as they fill in; keep the snapshot aircraft
    # inside the chosen range so nothing inside it is missing meanwhile. The radius
    # limits the foreign snapshot aircraft drawn and listed, never the headline
    # numbers: Israeli airlines are kept at any distance and the Worldwide number
    # counts the whole snapshot (headline.py).
    world, worldwide = headline.select_snapshot(
        world, live_hexes, lat, lon, radius_nm, MAX_RADIUS_NM
    )
    merged = [dict(r, world=False) for r in records or []] + [
        dict(w, world=True) for w in world if w.get("hex") not in live_hexes
    ]
    df = adsb.aircraft_frame(merged)

    now = datetime.now(TZ).strftime("%H:%M:%S")
    if records is None:
        dot = "<span class='fr-dot down' aria-hidden='true'></span>"
        live_state = (
            "Live feed paused, retrying shortly"
            if adsb.quota_wait_seconds() > 0
            else "Live feed not responding, retrying"
        )
    else:
        dot, live_state = live_status(live, paused, time.time(), now)
    world_state = f" · worldwide snapshot {clock(world_at)}" if show_world else ""
    try:
        import freshness

        world_dt = datetime.fromisoformat(world_at) if world_at else None
        if world_dt is not None and world_dt.tzinfo is None:
            world_dt = world_dt.replace(tzinfo=UTC)
        freshness.publish(
            world_dt or datetime.now(TZ),
            "OpenSky snapshot" if world_dt else "live map open; worldwide layer off",
            20 * 60,
        )
    except (OSError, ValueError):
        pass
    st.markdown(
        f"<div class='fr-status' aria-label='Feed status'>{dot}{live_state}{world_state}</div>",
        unsafe_allow_html=True,
    )
    if records is None:
        st.markdown(
            "<div class='fr-degraded' role='status'>"
            + html.escape(
                trust.degraded_line(
                    datetime.now(TZ), adsb.quota_wait_seconds(), show_world, world_at, paused
                )
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        trust.trust_strip_html(
            datetime.now(TZ),
            (live or {}).get("fetched_at"),
            world_at,
            show_world,
            radius_nm,
            (live or {}).get("oldest_fetched_at"),
        ),
        unsafe_allow_html=True,
    )
    # The trust strip above already states source, as-of, coverage radius
    # and worldwide scope; keep only what it does not say, in one line, so
    # the counts and map reach a phone first screen sooner.
    st.markdown(
        "<div class='fr-coverage'>Live tiles fill in nearest first "
        f"(adsb.lol answers up to {LIVE_FEED_MAX_NM} NM per point query). "
        "Missing: aircraft with no ADS-B, and anything the volunteer "
        "receivers do not hear.</div>",
        unsafe_allow_html=True,
    )
    if df.empty:
        if records is None:
            st.warning(
                "No aircraft to show right now because the live feed is not "
                "answering — this is a feed problem, not an empty sky. "
                "אין מטוסים להציג כרגע בגלל תקלת שידור, לא כי השמיים ריקים."
            )
        else:
            st.info("No aircraft in range right now. · אין מטוסים בטווח כרגע.")
        return

    df["world"] = df["world"].fillna(False).astype(bool)
    # Routes for live aircraft, and for Israeli carriers anywhere in the world.
    wanted = sorted(
        {
            c
            for c, w in zip(df["flight"], df["world"], strict=True)
            if c and (not w or adsb.is_israeli(c))
        }
    )
    df = decorate(add_routes(df, route_cache().lookup(wanted)))
    trails = update_trails(df[~df["world"]])  # world positions are 15 minutes apart
    shown = df[df["is_il"]] if only_israeli else df
    query = (find or "").strip()
    listed = (
        shown[adsb.query_mask(shown, query, ("flight", "Airline", "Route", "r", "hex", "t"))]
        if query
        else shown
    )
    # Hover text only for rows actually drawn/listed, not the whole world
    # snapshot on every refresh tick.
    snapshot_clock = clock(world_at)
    # Each live position is as old as the tile it came from: a "seen 2 s" report in a
    # 140 s old tile is really ~142 s old. Wide views mix tiles of different ages.
    oldest_tile_at = live.get("oldest_fetched_at")

    def _last_seen(row: dict) -> str:
        if row.get("world"):
            return f"snapshot {snapshot_clock}" if snapshot_clock else "snapshot"
        seen = row.get("seen_pos")
        if seen is None or (not isinstance(seen, str) and pd.isna(seen)):
            seen = row.get("seen")
        if seen is None or (not isinstance(seen, str) and pd.isna(seen)):
            return "not given"
        return seen_text(seen, tile_age(row, oldest_tile_at, time.time()))

    df["Last seen"] = [_last_seen(r) for r in df.to_dict("records")]
    df["Source"] = ["OpenSky Network snapshot" if w else "adsb.lol" for w in df["world"]]
    listed = df.loc[listed.index]
    if query:
        find_card(listed, query)
    listed_records = listed.to_dict("records")
    text_by_hex = {
        r["hex"]: tip_text(r, snapshot_clock, tile_age(r, oldest_tile_at, time.time()))
        for r in listed_records
    }
    df["head"] = [text_by_hex.get(h, ("", ""))[0] for h in df["hex"]]
    df["tip"] = [text_by_hex.get(h, ("", ""))[1] for h in df["hex"]]
    listed = df.loc[listed.index]

    airborne = df[~df["on_ground"]]
    il_air = airborne[airborne["is_airline"]]
    # Same rule as Sky over Israel (4X- tail, Israeli ICAO address or Israeli airline), within the live radius.
    within = [
        adsb.distance_nm(la, lo, lat, lon) <= radius_nm
        for la, lo in zip(df["lat"], df["lon"], strict=True)
    ]
    near = df[df["is_il"].to_numpy() & pd.Series(within, index=df.index).to_numpy()]
    row1 = st.columns(3)
    row1[0].metric(
        "Israeli airlines airborne (worldwide) · חברות ישראליות באוויר (בעולם)",
        len(il_air),
        border=True,
        help="Flights of El Al, Arkia, Israir, Sun d'Or and Air Haifa in the air anywhere in the world. "
        "Positions outside the live radius come from a snapshot up to 15 minutes old.",
    )
    row1[1].metric(
        "Israeli flights to Ben Gurion (any distance) · טיסות ישראליות לנתב״ג (כל מרחק)",
        len(inbound_israeli(df)),
        border=True,
        help="Israeli airline flights in the air whose destination is Ben Gurion, wherever they are now. "
        "The same flights as the 'Inbound to Ben Gurion' list on the Israeli flights tab.",
    )
    row1[2].metric(
        f"Israeli aircraft within {radius_nm} NM · מטוסים ישראליים עד {radius_nm} NM",
        len(near),
        border=True,
        help=f"Aircraft within {radius_nm} NM of the live centre with a 4X- tail, an Israeli ICAO address or an "
        "Israeli airline flight code, including those on the ground. The same rule as Sky over Israel, "
        "so the two numbers can be compared.",
    )
    row2 = st.columns(3)
    row2[0].metric(
        "Israeli flights from Ben Gurion · טיסות ישראליות מנתב״ג",
        int((il_air["From"] == "TLV").sum()),
        border=True,
        help="Israeli airline flights in the air whose origin is Ben Gurion.",
    )
    row2[1].metric(
        f"Live within {radius_nm} NM · שידור חי עד {radius_nm} NM",
        int((~df["world"]).sum()),
        border=True,
        help="Aircraft with a live position (adsb.lol). The rest come from the OpenSky snapshot, "
        "up to 15 minutes old.",
    )
    row2[2].metric(
        "Worldwide · בעולם",
        f"{worldwide:,}" if show_world else "off",
        help="Every aircraft the OpenSky Network sees, refreshed every 15 minutes (its free limit).",
        border=True,
    )

    if query:
        st.caption(
            f"{len(listed):,} aircraft {'matches' if len(listed) == 1 else 'match'} “{query}”. "
            "The numbers above still count everyone."
        )
        if listed.empty:
            st.info(
                "Nothing matches. Try a flight code such as ELY, an airline, or an airport code such as CDG."
            )

    tab_map, tab_il, tab_board, tab_all, tab_fleets, tab_mil = st.tabs(
        [
            "Live map · מפה חיה",
            "Israeli flights · טיסות ישראליות",
            "Ben Gurion · נתב״ג",
            "All aircraft · כל המטוסים",
            "Fleets · ציים",
            "Military · צבאי",
        ]
    )
    with tab_map:
        view = (lat, lon, VIEWS[view_name][2]) if view_name.startswith("🇮🇱") else VIEWS[view_name]
        visible = set(listed["hex"])
        st.markdown(
            "<p class='fr-sr-only'>Map of "
            f"{len(listed)} aircraft. The map itself is visual; the Israeli flights, "
            "Ben Gurion and All aircraft tabs below list the same aircraft as text, "
            "with altitude, speed, last-seen age and source.</p>",
            unsafe_allow_html=True,
        )
        st.pydeck_chart(
            civil_map(
                listed,
                {h: t for h, t in trails.items() if h in visible},
                view,
                (lat, lon),
                radius_nm,
                show_routes,
                as_of=now,
            ),
            height=640,
            key="fr_map",
        )
        st.markdown(
            "<div class='fr-legend' aria-label='Map legend · מקרא המפה'>"
            f"<span><i style='background:{GOLD}'></i>Israeli carriers (live)</span>"
            f"<span><i style='background:{SNAPSHOT_GOLD}'></i>Israeli carriers (snapshot, up to 15 min old)</span>"
            f"<span><i style='background:{INK}'></i>Live within {radius_nm} NM</span>"
            "<span><i style='background:#8c9bb9'></i>Worldwide snapshot</span>"
            f"<span><i class='line' style='background:{GOLD}'></i>Israeli routes (solid)</span>"
            "<span><i class='line' style='background:#969cbe;opacity:.35'></i>"
            "Non-Israeli routes (fainter backdrop)</span>"
            "<span><i class='line' style='background:#78c8ff'></i>Recent track</span>"
            f"<span><i class='line' style='background:{GOLD}'></i>Live range edge (solid ring)</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        # Text alternative to the canvas map above: same flights, no
        # hover or tap needed. Collapsed so the map keeps the screen.
        with st.expander("Flights on this map as text (no map needed)"):
            text_rows = map_text_rows(listed)
            if text_rows.empty:
                st.caption("No flights to list — nothing matches the current filter.")
            else:
                st.caption(
                    f"{len(text_rows):,} aircraft on this map, Israeli flights first"
                    + (" — showing the first 500; use Find a flight to narrow it down"
                       if len(text_rows) > 500 else "")
                    + ". Turn on Pause updates above to stop this list refreshing "
                    "while you read it."
                )
                st.dataframe(
                    text_rows.head(500),
                    hide_index=True,
                    height=420,
                    width="stretch",
                )
    with tab_il:
        table = schedule_table()
        now_local = datetime.now(TZ)
        panel = (
            il_air[adsb.query_mask(il_air, query, ("flight", "Airline", "Route", "r", "hex", "t"))]
            if query
            else il_air
        )
        if table is not None:
            with st.expander("Scheduled times for these flights", expanded=not panel.empty):
                schedule_panel(panel, table, now_local)
        israeli_flights(listed if query else df, live_delayed(live, time.time()))
    with tab_board:
        board_tab(schedule_table(), datetime.now(TZ))
    with tab_all:
        all_aircraft(df, listed)
    with tab_fleets:
        fleets_tab(df)
    with tab_mil:
        military(show_military, lat, lon)


def main() -> None:
    st.set_page_config(
        page_title="Sky Radar · Israel and worldwide",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    site_polish.apply(
        site_polish.Preview(
            title="Sky Radar · Israel and worldwide",
            description="Every El Al, Arkia, Israir, Sun d'Or and Air Haifa flight in the air, "
            "live over Israel and worldwide.",
            url="https://flights.ziondata.link",
            shell=trust.SHELL_TEXT,
        )
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='fr-hero'><h1>Sky Radar"
    " <span class='fr-he' dir='rtl' lang='he'>רדאר השמיים</span></h1>"
        "<p>Every Israeli airline flight in the air, over Israel and worldwide. "
        "See also <a href='https://planes.ziondata.link'>Sky over Israel</a> and "
        "<a href='https://ziondata.link/'>all projects</a>.</p>"
        "<p class='fr-hero-he' dir='rtl' lang='he'>כל טיסות החברות הישראליות באוויר, "
        "מעל ישראל ובעולם.</p></div>",
        unsafe_allow_html=True,
    )

    with st.expander("About this data · אודות הנתונים"):
        st.markdown(trust.about_markdown(trust.IAA_BOARD_URL))
        st.markdown(f"[Airports Authority flight table on data.gov.il ↗]({trust.IAA_BOARD_URL})")

    # Shareable state: ?find=ELY&view=world&radius=500 survives refresh/share/Back.
    _view_by_slug = {"israel": "🇮🇱 Israel", "europe": "🌍 Europe & ME", "world": "🌐 World"}
    if "fr_find" not in st.session_state:
        # ?flight=ELY001 is a permalink to one flight; it seeds the Find box.
        st.session_state["fr_find"] = st.query_params.get(
            "find", st.query_params.get("flight", "")
        )
    if "fr_view" not in st.session_state:
        st.session_state["fr_view"] = _view_by_slug.get(st.query_params.get("view", ""), DEFAULT_VIEW)
    if "fr_radius" not in st.session_state:
        try:
            st.session_state["fr_radius"] = min(MAX_RADIUS_NM, max(1, int(st.query_params.get("radius", DEFAULT_RADIUS_NM))))
        except (TypeError, ValueError):
            st.session_state["fr_radius"] = DEFAULT_RADIUS_NM

    controls = st.columns([2.4, 1, 1, 1, 1], vertical_alignment="center")
    with controls[0]:
        view_name = (
            st.segmented_control(
                "Map view · תצוגת מפה", list(VIEWS), label_visibility="collapsed", key="fr_view"
            )
            or DEFAULT_VIEW
        )
    with controls[1]:
        show_world = st.toggle(
            "Worldwide · בעולם", value=True, help="Every aircraft OpenSky sees, every 15 minutes"
        )
    with controls[2]:
        only_israeli = st.toggle("Israeli only · ישראליים בלבד", value=False)
    with controls[3]:
        show_routes = st.toggle("Routes · נתיבים", value=True)
    with controls[4]:
        paused = st.toggle(
            "Pause updates · השהיית עדכונים",
            value=False,
            help="Stop the automatic refresh so the page does not move while you read it",
        )
    find = st.text_input(
        "Find a flight · חיפוש טיסה",
        placeholder="Flight, airline, airport or tail — ELY, Arkia, CDG, 4X · טיסה, חברה או זנב",
        label_visibility="collapsed",
        key="fr_find",
        icon=":material/search:",
    )

    with st.sidebar:
        st.header("Settings · הגדרות")
        st.subheader("Live area")
        lat = st.number_input("Live centre latitude", value=DEFAULT_LAT, format="%.4f")
        lon = st.number_input("Live centre longitude", value=DEFAULT_LON, format="%.4f")
        radius_nm = st.slider(
            "Live radius (NM)",
            1,
            MAX_RADIUS_NM,
            key="fr_radius",
            help=f"Beyond {LIVE_FEED_MAX_NM} NM, live positions refresh in turns, nearest first.",
        )
        st.subheader("Updates & layers")
        refresh_s = st.slider("Refresh every (sec)", 5, 60, 10)
        show_military = st.toggle("Military aircraft", value=True)
        st.caption(
            "Live aircraft: adsb.lol. Worldwide: OpenSky snapshot, every 15 minutes. Routes: adsbdb."
        )

    _slug_by_view = {v: k for k, v in _view_by_slug.items()}
    for _key, _value, _default in (
        ("find", find.strip(), ""),
        ("view", _slug_by_view.get(view_name, ""), "europe"),
        ("radius", str(radius_nm), str(DEFAULT_RADIUS_NM)),
    ):
        if _value and _value != _default:
            if st.query_params.get(_key) != _value:
                st.query_params[_key] = _value
        elif _key in st.query_params:
            del st.query_params[_key]
    # A ?flight= permalink that no longer matches the Find box is stale; drop it
    # so a copied address never promises a flight the page is not showing.
    if "flight" in st.query_params and st.query_params["flight"] != find.strip():
        del st.query_params["flight"]

    refreshing = st.fragment(run_every=None if paused else refresh_s)(live_view)
    refreshing(
        lat,
        lon,
        radius_nm,
        view_name,
        show_world,
        only_israeli,
        show_routes,
        show_military,
        find,
        paused,
    )

    # Below the live view, not above it: on a phone this 190px widget
    # otherwise pushes the status, counts and map off the first screen.
    # It reads the same controls, so the shared URL is unchanged.
    st.markdown("<div class='fr-section'>Share or save this view</div>", unsafe_allow_html=True)
    components.html(
        trust.presets_html(
            trust.preset_url(find, _slug_by_view.get(view_name, ""), radius_nm)
        ),
        height=190,
    )


main()
