"""
Live map: every bus in the chosen area, coloured by speed, with a short trail
behind it. Click a bus (or pick a line) to follow that line.

"Near me" uses the visitor's own location: the buses around them and a
departures board for the stops within a short walk.

The data section is a fragment, so auto-refresh re-runs only the map and the
numbers, not the whole page. The map's starting view never changes between
refreshes, so a visitor's pan and zoom survive each update.
"""

from __future__ import annotations

import math

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st
import traffic_speed
from api_client import StrideAPIError, StrideValidationError
from config import (
    COUNTRY_LOOKBACK_MIN,
    DEFAULT_LOOKBACK_MIN,
    DEFAULT_PLACE,
    GRID,
    HIGHLIGHT,
    INK,
    INK_2,
    LEGACY_PLACE_NAMES,
    LIVE_REFRESH_EVERY,
    LOOKBACK_CHOICES_MIN,
    MUTED,
    NEAR_ME,
    NEAR_ME_RADIUS_KM,
    NEAR_ME_ZOOM,
    NEARBY_STOPS_RADIUS_M,
    NEARBY_WINDOW_MIN,
    OPERATOR_COLORS,
    OPERATOR_FAMILIES,
    OTHER_OPERATOR_COLOR,
    PLACES,
    SERIES_1,
    SPEED_BANDS,
    SPEED_RADIUS_M,
    SURFACE,
    Place,
    hex_to_rgb,
)
from data_processor import (
    bilingual_text,
    build_trails,
    bus_tooltip_fields,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    nearby_departures_board,
    speed_band_index,
    speed_band_labels,
)
from ui_components import (
    FONT_STACK,
    LIVE_NOTE,
    english_names,
    fetch_live_pings,
    fetch_live_pings_near,
    fetch_nearby_arrivals,
    fetch_route_shape,
    hbar_chart,
    hero,
    israel_now,
    israel_today,
    legend,
    line_catalog,
    line_filters,
    lines_at_stops,
    location_control,
    map_deck,
    my_location,
    nearby_stops,
    report_api_error,
    rounded,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
    you_are_here_layers,
)

ALL_LINES = "__all__"
MAP_KEY = "live_map"
MAP_HEIGHT = 560
LINE_KEY = "follow"

_OPERATOR_RGB = {name: hex_to_rgb(color, 235) for name, color in OPERATOR_COLORS.items()}
_OTHER_OPERATOR_RGB = hex_to_rgb(OTHER_OPERATOR_COLOR, 235)
_HIGHLIGHT_RGB = hex_to_rgb(HIGHLIGHT, 245)
_MUTED_RGB = hex_to_rgb(MUTED, 120)


def _area_index(areas: list[str]) -> int:
    return areas.index(DEFAULT_PLACE)


def _sync_area_query_param() -> None:
    """Keep query params in sync with the area widget without bind="query-params"
    (which blocks st.switch_page)."""
    val = st.session_state.get("area", "")
    if val:
        st.query_params["area"] = val
    else:
        st.query_params.pop("area", None)


# Scoped to this page: the map comes first, so everything above it stays small.
_PAGE_CSS = f"""
<style>
.st-key-live_page .page-title {{ font-size: 1.7rem; line-height: 1.2; margin-bottom: .2rem; }}
[data-testid="stMainBlockContainer"]:has(.st-key-live_page) {{ padding-top: 3.9rem; }}
[data-testid="stMainBlockContainer"]:has(.st-key-live_page) .brand {{ margin: 0; }}
/* Keyboard focus, clear on every control and on the map itself. */
.st-key-live_page :is(button, a, summary, canvas, [tabindex]):not(input):focus-visible,
.st-key-live_page .react-aria-ComboBox > [role="group"]:has(input:focus-visible) {{
    outline: 3px solid #ffffff !important; outline-offset: 2px; border-radius: 8px; }}
.st-key-live_page .react-aria-ComboBox :is(input, button) {{ outline: none !important; }}
.st-key-live_page canvas:focus-visible {{ outline-offset: -3px; }}
.st-key-live_page .mapboxgl-ctrl-group {{ transform: translateX(-10px); border: 1px solid {INK_2}; border-radius: 8px; overflow: hidden; }}
.st-key-live_page [data-testid="stDeckGlJsonChart"] canvas {{ border-radius: 10px; }}
.st-key-live_page [data-testid="stAlert"] {{ margin-top: .6rem; }}
.st-key-live_page .mapboxgl-canvas {{ filter: brightness(1.35); }}  /* lifts the place names */
.map-wait .bar {{ width: 200px; height: 6px; margin: .5rem auto 0; border-radius: 2px; background:
    linear-gradient(90deg, {MUTED} 0 25%, {SERIES_1} 45% 55%, {MUTED} 75% 100%) 0 0 / 300% 100%; animation: wait 1.6s linear infinite; }}
@keyframes wait {{ from {{ background-position: 100% 0; }} to {{ background-position: 0 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .map-wait .bar {{ animation: none; }} }}
.st-key-live_page :is(.maplibregl-ctrl-group, .mapboxgl-ctrl-group) button {{ width: 40px; height: 40px; }}
.st-key-live_page :is(.maplibregl-ctrl-attrib, .mapboxgl-ctrl-attrib) {{ background: rgba(11,11,11,.85) !important; }}
.st-key-live_page :is(.maplibregl-ctrl-attrib, .mapboxgl-ctrl-attrib) a {{ color: {INK} !important; }}
.st-key-live_page .hero {{ margin: 0; }}
.st-key-live_page .hero-number {{ font-size: 2.1rem; }}
.st-key-live_page .hero-label {{ font-size: 1.05rem; }}
.st-key-live_page .hero-sub {{ margin-bottom: .55rem; }}
.map-wait {{ display: grid; place-content: center; text-align: center; gap: .3rem; height: 560px;
             border: 1px solid {GRID}; border-radius: 10px; background: {SURFACE}; color: {INK_2}; }}
.map-wait b {{ color: {INK}; font-size: 1.15rem; }}
.speed-key {{ display: inline-flex; align-items: center; gap: .35rem; }}
.speed-key i {{ display: inline-block; border-radius: 50%; background: {INK_2}; }}
@media (max-width: 640px) {{
  .st-key-live_bar div[data-testid="stHorizontalBlock"] {{ flex-direction: row; flex-wrap: wrap; gap: .6rem; }}
  .st-key-live_bar div[data-testid="stColumn"] {{ flex: 1 1 calc(50% - .3rem); width: auto; min-width: 0; }}
  /* Title and options share a row, then area and location. */
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(1) {{ order: 1; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(4) {{ order: 2; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(2) {{ order: 3; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(3) {{ order: 4; }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) .brand {{ display: none; }}
  .st-key-live_page :is(.maplibregl-ctrl-group, .mapboxgl-ctrl-group) button {{ width: 44px; height: 44px; }}
  .st-key-live_page .mapboxgl-ctrl-group {{ transform: translateX(-14px); }}
  /* One page menu, not two; the picked town says "area" by itself. */
  [data-testid="stApp"]:has(.st-key-live_page) [data-testid="stExpandSidebarButton"] {{ display: none; }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) .st-key-mobile_nav label,
  .st-key-live_page .st-key-area label {{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) .st-key-mobile_nav {{ margin: 0; }}
  .st-key-live_page .page-title {{ font-size: 1.45rem; margin: 0; padding-bottom: .95rem; white-space: nowrap; }}
  .st-key-live_page .hero-number {{ font-size: 1.4rem; }}
  .st-key-live_page .hero-label {{ font-size: 1rem; }}
  .st-key-live_page .hero {{ gap: 0 .4rem; }}
  .st-key-live_page .hero-sub {{ margin-bottom: .5rem; }}
  .st-key-live_bar .stPopover button, .st-key-live_bar .react-aria-ComboBox > [role="group"] {{ min-height: 42px; }}
  .st-key-live_page :is(.react-aria-ComboBox > [role="group"], .stPopover button) {{ min-height: 42px; }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) {{ padding-top: 2.6rem; }}
  .st-key-live_follow div[data-testid="stHorizontalBlock"] {{ flex-direction: row; flex-wrap: wrap; gap: .6rem; }}
  .st-key-live_follow div[data-testid="stColumn"] {{ flex: 1 1 30%; width: auto; min-width: 0; }}
  .st-key-live_follow div[data-testid="stColumn"]:first-child {{ flex-basis: 100%; }}
  .st-key-live_follow div[data-testid="stColumn"]:nth-child(2) {{ flex-basis: 55%; }}
  .st-key-live_page [data-testid="stDeckGlJsonChart"],
  .st-key-live_page div:has(> [data-testid="stDeckGlJsonChart"]), .map-wait {{ height: 58vh !important; }}
  .st-key-live_page .st-key-live_map {{ height: 58vh !important; flex-basis: 58vh !important; }}
}}
</style>
"""


def render() -> None:
    with st.container(key="live_page"):
        _render()


def _render() -> None:
    with st.container(key="live_bar"):
        # Same edges as the row below: these widths and those there add up to one grid.
        c_title, c_area, c_loc, c_options = st.columns(
            [561.3, 235, 202.4, 201.3], vertical_alignment="bottom"
        )
    c_title.markdown(
        _PAGE_CSS + "<div class='page-title'>Every bus, live</div>", unsafe_allow_html=True
    )
    with c_loc:
        here = location_control("geo_live", on_first_fix=_switch_to_near_me)
    options = c_options.popover("Map options", icon=":material/tune:", width="stretch")
    areas = [NEAR_ME, *PLACES]
    if st.session_state.get("area") in LEGACY_PLACE_NAMES:  # old links said "Tel Aviv"
        st.session_state["area"] = LEGACY_PLACE_NAMES[st.session_state["area"]]
    # Initialise from query param (without bind="query-params", which blocks switch_page).
    if "area" not in st.session_state and st.query_params.get("area"):
        _area_val = st.query_params.get("area")
        if _area_val in LEGACY_PLACE_NAMES:
            _area_val = LEGACY_PLACE_NAMES[_area_val]
        if _area_val in areas:
            st.session_state["area"] = _area_val
    place_name = c_area.selectbox(
        "Area",
        areas,
        index=_area_index(areas),
        key="area",
        on_change=_sync_area_query_param,
    )
    if place_name == NEAR_ME:
        if here is None:
            st.info(
                "Tap **Use my location** to see the buses and stops around you. "
                "Your location isn't saved.",
                icon=":material/near_me:",
            )
            return
        lat, lon = rounded(here)
        place = Place(NEAR_ME, lat, lon, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
    else:
        place = PLACES[place_name]
    if place.is_country:
        options.segmented_control(
            "Show the last",
            [COUNTRY_LOOKBACK_MIN],
            default=COUNTRY_LOOKBACK_MIN,
            format_func=lambda m: f"{m} min",
            disabled=True,
            key="mins_country",
            help="The whole-country view always shows the last 5 minutes.",
        )
        lookback = COUNTRY_LOOKBACK_MIN
    else:
        lookback = (
            options.segmented_control(
                "Show the last",
                LOOKBACK_CHOICES_MIN,
                default=DEFAULT_LOOKBACK_MIN,
                format_func=lambda m: f"{m} min",
                required=True,
                key="mins",
                help="Buses seen in this window. Longer windows draw longer trails.",
            )
            or DEFAULT_LOOKBACK_MIN
        )
    auto = options.toggle(
        "Auto-refresh",
        value=True,
        key="auto",
        help=f"Updates every {LIVE_REFRESH_EVERY.rstrip('s')} seconds.",
    )
    options.toggle(
        "Traffic speed from buses",
        value=False,
        key="traffic_speed",
        help="Shade the map by the median speed of moving buses in 300 m cells. "
        "A prototype traffic signal: buses stopped at stops or lights count as stopped.",
    )

    if auto:
        _live_auto(place, lookback)
    else:
        _live_manual(place, lookback)


def _why_quiet(now: pd.Timestamp) -> str:
    """The likely reason there are no buses, for this hour of this day."""
    if now.hour >= 23 or now.hour < 5:
        return "Most lines don't run late at night."
    if (now.weekday() == 4 and now.hour >= 16) or (now.weekday() == 5 and now.hour < 18):
        return "Most lines don't run on Shabbat."
    return "Buses normally run at this hour, so the feed may be having trouble."


def _look_back(minutes: int) -> None:
    st.session_state["mins"] = minutes


def _base_map(place: Place, here: dict | None) -> None:
    """The map with no buses on it, so a quiet or failed feed never leaves a blank page."""
    map_deck(
        you_are_here_layers(here),
        lat=place.lat,
        lon=place.view_lon or place.lon,
        zoom=place.zoom,
        height=MAP_HEIGHT,
        key=MAP_KEY,
        on_select="rerun",
    )


def _feed_failed(err: StrideAPIError, place: Place, here: dict | None) -> None:
    if isinstance(err, StrideValidationError):
        report_api_error(err, where="live bus positions")
        return
    again = (
        f" This page tries again every {LIVE_REFRESH_EVERY.rstrip('s')} seconds."
        if st.session_state.get("auto", True)
        else ""
    )
    st.warning(
        f"The live bus feed isn't answering, so no buses are shown. "
        f"Checked at {israel_now():%H:%M}.{again}",
        icon=":material/warning:",
    )
    st.button("Try again now", icon=":material/refresh:", key="live_retry")
    _base_map(place, here)


def _switch_to_near_me() -> None:
    st.session_state["area"] = NEAR_ME


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _live_auto(place: Place, lookback: int) -> None:
    _live_body(place, lookback)


@st.fragment
def _live_manual(place: Place, lookback: int) -> None:
    if st.button("Refresh now", icon=":material/refresh:"):
        fetch_live_pings.clear()
        fetch_live_pings_near.clear()
    _live_body(place, lookback)


# ---------------------------------------------------------------------------


def _live_body(place: Place, lookback: int) -> None:
    near_me = place.name == NEAR_ME
    here = my_location()
    # Only the first load of a view shows the placeholder: later refreshes keep the map in place.
    view = f"{place.name}|{lookback}"
    waiting = st.empty()
    if st.session_state.get("_live_view") != view:
        waiting.markdown(
            "<div class='map-wait' role='status'><b>Loading live buses…</b>"
            "<span>The first load can take a few seconds.</span><span class='bar'></span></div>",
            unsafe_allow_html=True,
        )
    try:
        if near_me:
            pings, fetched_at, truncated = fetch_live_pings_near(place.lat, place.lon, lookback)
        else:
            pings, fetched_at, truncated = fetch_live_pings(place.name, lookback)
    except StrideAPIError as e:
        waiting.empty()
        _feed_failed(e, place, here)
        return
    waiting.empty()
    st.session_state["_live_view"] = view
    if truncated:
        st.warning(
            "The live feed hit its row cap, so the oldest reports in this window are missing. "
            "The count below is short. Shorten the look-back for a complete picture.",
            icon="⚠️",
        )

    buses = latest_per_vehicle(pings)
    if buses.empty:
        st.info(
            f"No buses have reported in this area in the last {lookback} minutes "
            f"(checked at {fetched_at:%H:%M}). {_why_quiet(fetched_at)}",
            icon=":material/info:",
        )
        longest = max(LOOKBACK_CHOICES_MIN)
        longer = not place.is_country and lookback < longest
        if longer and st.button(
            f"Look back {longest} minutes", on_click=_look_back, args=(longest,)
        ):
            st.rerun()
        # Still show where "here" is: the base map and, if shared, your position.
        _base_map(place, here)
        if near_me:
            _nearby_board(place, here, pings)
        return

    now_utc = pd.Timestamp.now(tz="UTC")
    catalog = line_catalog()
    buses = _decorate(buses, now_utc, pings, lookback, catalog)
    pings = pings.assign(line_key=_line_keys(pings))

    # ---- Headline ---------------------------------------------------------
    if place.is_country:
        where = "across Israel"
    elif near_me:
        where = f"within {NEAR_ME_RADIUS_KM:g} km of you"
    else:
        where = f"around {place.name}"
    newest_age = (now_utc - buses["recorded_at_time"].max()).total_seconds()
    per_line = _per_line(buses)
    _apply_map_click(set(per_line["line_key"]))
    labels = _line_labels(per_line)

    # ---- Headline and "follow a line", side by side above the map ------------
    with st.container(key="live_follow"):
        c_count, c_follow, c_filter = st.columns([560, 440, 200], vertical_alignment="bottom")
    with c_filter.popover("Filter", icon=":material/filter_list:", width="stretch"):
        shown, filtered = line_filters(per_line, "lf")
        if filtered:
            st.caption(f"{len(shown):,} of {len(per_line):,} lines match. " + LIVE_NOTE)
    options = [ALL_LINES, *shown["line_key"].tolist()]
    current = st.session_state.get(LINE_KEY, ALL_LINES)
    if current not in options and current in labels:
        options.append(current)  # a bus you clicked stays followed even if the filters skip it
    if current not in options:
        st.session_state[LINE_KEY] = ALL_LINES
    followed = c_follow.selectbox(
        "Follow a line",
        options,
        format_func=lambda k: labels[k],
        key=LINE_KEY,
        help="Highlights that line's buses and draws its route. You can also click a bus on the map.",
    )
    highlight = followed != ALL_LINES
    updated = f"Updated {fetched_at:%H:%M} Israel time, last {lookback} minutes"
    if newest_age >= 120:
        updated += f", newest report {humanize_age(newest_age)}"
    with c_count:
        if highlight:
            row = per_line.loc[per_line["line_key"] == followed].iloc[0]
            hero(
                f"{row['n']:,}",
                f"{'bus' if row['n'] == 1 else 'buses'} on {row['line_name'].lower()}, "
                f"{iso(row['operator'])}",
                updated,
            )
        else:
            hero(
                f"{len(buses):,}",
                f"{'bus' if len(buses) == 1 else 'buses'} {where}",
                updated,
            )

    # ---- Map ----------------------------------------------------------------
    layers = _map_layers(
        pings, buses, followed if highlight else None, place.is_country, lookback, now_utc
    )
    if st.session_state.get("traffic_speed"):
        grid = traffic_speed.speed_grid(buses)
        if grid.empty:
            st.caption(
                "Traffic speed needs at least 3 moving buses in a 300 m cell — not enough here yet."
            )
        else:
            rows = [
                {
                    "lon": float(r.lon),
                    "lat": float(r.lat),
                    "color": list(r.color),
                    "title_html": f"~{r.kmh:.0f} km/h",
                    "to_html": f"Median speed of {int(r.n)} moving buses",
                    "info": "Traffic speed from buses · prototype",
                }
                for r in grid.itertuples()
            ]
            layers = [
                pdk.Layer(
                    "ScatterplotLayer",
                    id="traffic_speed",
                    data=rows,
                    get_position="[lon, lat]",
                    get_fill_color="color",
                    get_radius=220,
                    radius_min_pixels=6,
                    radius_max_pixels=28,
                    pickable=True,
                    opacity=0.6,
                )
            ] + layers
            st.caption(
                "Traffic speed from buses: green ≥30 km/h, amber 15–30, red under 15 "
                "(median of moving buses in each 300 m cell, at least 3 buses)."
            )
    layers += you_are_here_layers(here)
    lat, lon, zoom = place.lat, place.view_lon or place.lon, place.zoom
    if highlight and not place.is_country:
        # From the route, not the buses, so the view holds still between refreshes.
        paths = [layer.data for layer in layers if layer is not None and layer.id == "route"]
        points = [p for rows in paths for r in rows for p in r["path"]]
        lat, lon, zoom = _fit(points) if points else (lat, lon, zoom)
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        tooltip=tooltip_html(
            [("", "{to_html}"), ("", "{info}")],
            title="{title_html}",
        ),
        height=MAP_HEIGHT,
        key=MAP_KEY,
        on_select="rerun",
    )
    # The base map is near black, so with every bus on it, blending lets the place names show
    # through the dots. A followed line has solid labels, so it is drawn normally.
    blend = "normal" if highlight else "screen"
    st.html(f"<style>.st-key-live_page #deckgl-overlay {{ mix-blend-mode: {blend}; }}</style>")
    _map_key(buses, followed if highlight else None, here)

    if near_me:
        _nearby_board(place, here, pings)

    # ---- Figures ------------------------------------------------------------
    section(f"All lines {where}")
    moving_share, typical = trend_figures(buses)
    thin = len(buses) < MIN_TREND_BUSES
    trend_note = (
        f"Needs at least {MIN_TREND_BUSES} buses in view; there are {len(buses):,} now."
        if thin
        else None
    )
    stat_tiles(
        [
            (
                "Lines running",
                f"{buses['line_key'].nunique():,}",
                "Distinct lines with at least one bus reporting.",
            ),
            (
                "Moving right now",
                "–" if thin else f"{moving_share:.0%}",
                trend_note
                or f"Share of buses going faster than {SPEED_BANDS[0].upper_kmh:g} km/h; "
                "the rest are at stops, lights or terminals.",
            ),
            (
                "Typical speed",
                "–" if thin or pd.isna(typical) else f"{typical:.0f} km/h",
                trend_note or "Median speed of the buses that are moving.",
            ),
            ("Operators", f"{buses['operator'].nunique():,}", "Bus companies with buses in view."),
        ]
    )

    # ---- Rankings -----------------------------------------------------------
    c_lines, c_ops = st.columns(2, gap="large")
    with c_lines:
        section("Busiest lines right now", "Buses currently on the road, per line.")
        top_lines = (
            buses.groupby("line_key")
            .agg(
                line=("line_name", "first"),
                operator=("operator", "first"),
                buses=("vehicle", "count"),
                to=("to_label", "first"),
            )
            .reset_index()
            .sort_values(["buses", "line"], ascending=[False, True])
            .head(10)
        )
        top_lines["label"] = top_lines["line"] + " · " + top_lines["operator"].map(iso)
        # Two different lines can share a number and operator; tell them apart
        # (bars with the same label would otherwise be drawn as one).
        dup = top_lines["label"].duplicated(keep=False)
        top_lines.loc[dup, "label"] += " · to " + top_lines.loc[dup, "to"].astype(str)
        dup = top_lines["label"].duplicated(keep=False)
        top_lines.loc[dup, "label"] += " (" + top_lines.loc[dup, "line_key"].astype(str) + ")"
        hbar_chart(
            top_lines,
            label="label",
            value="buses",
            value_title="Buses on the road",
            tooltip=[
                alt.Tooltip("label:N", title="Line"),
                alt.Tooltip("buses:Q", title="Buses", format=","),
            ],
        )
    with c_ops:
        section("Buses by operator", "Who is running the buses in view.")
        ops = buses["operator"].value_counts()
        top = ops.head(7)
        other = ops.iloc[7:].sum()
        ops_df = pd.DataFrame({"operator": top.index, "buses": top.values})
        if other:
            ops_df.loc[len(ops_df)] = [f"Other ({len(ops) - 7} operators)", int(other)]
        hbar_chart(
            ops_df,
            label="operator",
            value="buses",
            value_title="Buses on the road",
            keep_order=True,
            colors={op: OPERATOR_COLORS.get(op, OTHER_OPERATOR_COLOR) for op in ops_df["operator"]},
            tooltip=[
                alt.Tooltip("operator:N", title="Operator"),
                alt.Tooltip("buses:Q", title="Buses", format=","),
            ],
        )

    with st.expander(f"All {len(buses):,} buses as a table"):
        table = buses.sort_values(["line_num", "line", "operator"]).assign(
            to_text=lambda d: [
                bilingual_text(a, b) for a, b in zip(d["to_label"], d["to_label_he"], strict=False)
            ],
            operator_text=lambda d: d["operator"].map(iso),
            speed=lambda d: d["velocity"].round().astype(int),
        )[["line_name", "operator_text", "service", "to_text", "speed", "age", "vehicle"]]
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            height=380,
            column_config={
                "line_name": st.column_config.TextColumn("Line", width="small"),
                "operator_text": st.column_config.TextColumn("Operator"),
                "service": st.column_config.TextColumn("Type", width="small"),
                "to_text": st.column_config.TextColumn("Heading to", width="large"),
                "speed": st.column_config.ProgressColumn(
                    "Speed (km/h)", format="%d", min_value=0, max_value=100
                ),
                "age": st.column_config.TextColumn("Last report"),
                "vehicle": st.column_config.TextColumn("Vehicle number"),
            },
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fit(points: list[list[float]]) -> tuple[float, float, float]:
    """(lat, lon, zoom) that shows every [lon, lat] point with a margin, on a phone too."""
    lons, lats = [p[0] for p in points], [p[1] for p in points]
    lat, lon = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
    metres_x = (max(lons) - min(lons)) * 111_320 * math.cos(math.radians(lat))
    metres_y = (max(lats) - min(lats)) * 110_570
    per_pixel = max(metres_x / 330, metres_y / (MAP_HEIGHT - 130), 2.0)
    world = 78_271.5 * math.cos(math.radians(lat))  # metres per pixel at zoom 0
    return lat, lon, round(min(15.0, math.log2(world / per_pixel)), 2)


def _map_key(buses: pd.DataFrame, followed: str | None, here: dict | None) -> None:
    """What the colours and sizes on the map mean, right under it."""
    you = [("You", INK, "ring")] if here else []
    if followed:
        sample = buses.loc[buses["line_key"] == followed].iloc[0]
        legend(
            "",
            [
                (f"{sample['line_name']}, arrow shows its heading", HIGHLIGHT, "bus"),
                ("Route", HIGHLIGHT, "line"),
                ("Stop", INK, "dot"),
                ("Other buses", MUTED, "dot"),
                *you,
            ],
        )
        link = f"/lines?line={sample['line']}" if sample["line"] not in ("", "?") else "/lines"
        c_all, c_link = st.columns([1, 3], vertical_alignment="center")
        c_all.button(
            "Show all lines", on_click=_clear_follow, icon=":material/close:", width="stretch"
        )
        c_link.markdown(f"[Timetable and every stop for {sample['line_name'].lower()}]({link})")
        return
    legend(
        "Company",
        [(family, color, "dot") for family, _, color in OPERATOR_FAMILIES]
        + [("Other companies", OTHER_OPERATOR_COLOR, "dot"), ("Bus routes", MUTED, "line")]
        + you,
    )
    sizes = "".join(
        f"<span class='speed-key'><i style='width:{px}px;height:{px}px' aria-hidden='true'></i>"
        f"{label}</span>"
        for px, label in zip((5, 8, 11, 14), speed_band_labels(), strict=True)
    )
    st.markdown(
        f"<div class='legend'><span class='title'>Speed</span>{sizes}</div>",
        unsafe_allow_html=True,
    )
    st.caption("Click a bus to follow its line. Zoom in to see line numbers.")


def _line_keys(df: pd.DataFrame) -> pd.Series:
    """Stable id for a line (both directions): its 'makat' number, else the line_ref."""
    mkt = df["route_mkt"].astype("string")
    fallback = "lr" + df["line_ref"].astype("string").fillna("?")
    return mkt.fillna(fallback)


def _decorate(
    buses: pd.DataFrame,
    now_utc: pd.Timestamp,
    pings: pd.DataFrame,
    lookback: int,
    catalog: pd.DataFrame,
) -> pd.DataFrame:
    age_s = (now_utc - buses["recorded_at_time"]).dt.total_seconds()
    velocity = buses["velocity"].fillna(0).clip(lower=0)
    line_key = _line_keys(buses)
    kind_of = dict(zip(catalog["key"], catalog["kind"], strict=False)) if not catalog.empty else {}
    night_of = (
        dict(zip(catalog["key"], catalog["night"], strict=False)) if not catalog.empty else {}
    )
    speed = velocity.round().astype(int)
    ages = [humanize_age(s) for s in age_s]
    tip = bus_tooltip_fields(buses, now_utc, pings, lookback)
    has_number = ~buses["route_short_name"].isin(["", "?"])
    return buses.assign(
        velocity=velocity,
        line=buses["route_short_name"].where(has_number, buses["service"]),
        line_num=pd.to_numeric(buses["route_short_name"].str.extract(r"(\d+)")[0], errors="coerce"),
        line_key=line_key,
        kind=line_key.map(kind_of).fillna(buses["service"]),
        night=line_key.map(night_of).fillna(False).astype(bool),
        speed_txt=speed.astype(str) + " km/h",
        age=ages,
        band=speed_band_index(velocity),
        **{col: tip[col].to_numpy() for col in ("title_html", "to_html", "info")},
    )


_UNIT = {"Train": "train", "Light rail": "tram", "Cable car": "cabin"}


MIN_TREND_BUSES = 10  # below this, "share moving" and "typical speed" say more than the data does


def trend_figures(buses: pd.DataFrame) -> tuple[float, float]:
    """Share of buses moving (0-1) and the median speed of those moving (km/h, NaN if none)."""
    if buses.empty:
        return float("nan"), float("nan")
    moving = buses["velocity"] >= SPEED_BANDS[0].upper_kmh
    return float(moving.mean()), float(buses.loc[moving, "velocity"].median())


def _per_line(buses: pd.DataFrame) -> pd.DataFrame:
    """One row per line on the road, with what the filters need."""
    return (
        buses.groupby("line_key")
        .agg(
            line=("line", "first"),
            line_name=("line_name", "first"),
            operator=("operator", "first"),
            service=("service", "first"),
            kind=("kind", "first"),
            night=("night", "first"),
            to=("to_label", "first"),
            n=("vehicle", "count"),
            num=("line_num", "first"),
        )
        .reset_index()
        .sort_values(["num", "line", "operator"])
        .reset_index(drop=True)
    )


def _line_labels(per_line: pd.DataFrame) -> dict[str, str]:
    labels = {ALL_LINES: "All lines"}
    for row in per_line.itertuples():
        unit = _UNIT.get(row.service, "bus")
        plural = unit if row.n == 1 else ("buses" if unit == "bus" else unit + "s")
        labels[row.line_key] = f"{row.line_name} · {iso(row.operator)} ({row.n:,} {plural})"
    return labels


def _apply_map_click(options: set[str]) -> None:
    """Turn a click on a bus into 'follow this line' (before the selectbox exists)."""
    state = st.session_state.get(MAP_KEY)
    objects = {}
    if state is not None:
        try:
            objects = state["selection"]["objects"] or {}
        except (KeyError, TypeError):
            objects = {}
    clicked = objects.get("buses") or []
    if not clicked:
        st.session_state["_last_click"] = None
        return
    obj = clicked[0]
    token = f"{obj.get('vehicle')}|{obj.get('line_key')}"
    if st.session_state.get("_last_click") == token:
        return
    st.session_state["_last_click"] = token
    if obj.get("line_key") in options:
        st.session_state[LINE_KEY] = obj["line_key"]


def _clear_follow() -> None:
    st.session_state[LINE_KEY] = ALL_LINES


def _on_lines(df: pd.DataFrame, shapes) -> pd.DataFrame:
    """The same pings, each moved onto the street its line drives along."""
    if df.empty or "line_ref" not in df.columns:
        return df
    lat, lon, _ = shapes.snap(df["line_ref"].tolist(), df["lat"], df["lon"])
    return df.assign(lat=lat, lon=lon)


def _trace_layers(buses: pd.DataFrame, shapes, followed: str | None) -> list[pdk.Layer]:
    """Every line on the road, drawn along its streets.

    The followed line is left out (its route is drawn by _route_layers). When a line is
    followed, the others are dimmed so that line stands out."""
    lines = buses.dropna(subset=["line_ref"]).drop_duplicates("line_ref")
    paths = []
    for ref, key in zip(lines["line_ref"], lines["line_key"], strict=False):
        if followed and key == followed:
            continue
        path = shapes.path(int(ref))
        if not path:
            continue
        # One quiet colour: the dots carry the company, the lines only show where buses run.
        color = hex_to_rgb(MUTED, 40 if followed else 85)
        paths.append({"path": path, "color": color})
    if not paths:
        return []
    return [
        pdk.Layer(
            "PathLayer",
            id="traces",
            data=paths,
            get_path="path",
            get_color="color",
            width_min_pixels=1,
            width_max_pixels=2.5,
            cap_rounded=True,
            joint_rounded=True,
        )
    ]


def _map_layers(
    pings: pd.DataFrame,
    buses: pd.DataFrame,
    followed: str | None,
    is_country: bool,
    lookback: int,
    now_utc: pd.Timestamp,
) -> list[pdk.Layer | None]:
    # Across the country the lines are too many to draw, so buses stay where they report.
    shapes = None if is_country else street_shapes()
    if shapes is not None:
        buses = _on_lines(buses, shapes)
        pings = _on_lines(pings, shapes)
    if followed:
        is_hl = buses["line_key"] == followed
        colors = [(_HIGHLIGHT_RGB if h else _MUTED_RGB) for h in is_hl]
    else:
        is_hl = pd.Series(False, index=buses.index)
        # Standing buses fade back, so the moving ones read first.
        colors = [
            [*_OPERATOR_RGB.get(op, _OTHER_OPERATOR_RGB)[:3], 235 if band else 185]
            for op, band in zip(buses["operator"], buses["band"], strict=True)
        ]

    radii = [SPEED_RADIUS_M[b] for b in buses["band"]]
    cols = ["lon", "lat", "line", "title_html", "to_html", "info", "vehicle", "line_key"]
    # The feed sends 0 both for due north and for "not known", so 0 gets no arrow.
    bearing = buses["bearing"].fillna(0) if "bearing" in buses.columns else 0
    records = (
        buses[cols]
        .assign(color=colors, radius=radii, angle=-bearing, heading=bearing != 0, arrow="▲")
        .to_dict("records")
    )
    # Draw the followed line last so its buses sit on top.
    records.sort(key=lambda r: r["line_key"] == followed)

    layers: list[pdk.Layer | None] = []

    if shapes is not None:
        layers += _trace_layers(buses, shapes, followed)

    if not is_country:
        start = now_utc - pd.Timedelta(minutes=lookback)
        trail_pings = pings if not followed else pings[pings["line_key"] == followed]
        trails = build_trails(trail_pings, start)
        # Neutral trails, so a bus's trail is not mistaken for the green of one company.
        trail_rgb = hex_to_rgb(HIGHLIGHT, 200) if followed else hex_to_rgb(INK, 16)
        if trails:
            layers.append(
                pdk.Layer(
                    "TripsLayer",
                    id="trails",
                    data=trails,
                    get_path="path",
                    get_timestamps="timestamps",
                    get_color=trail_rgb,
                    width_min_pixels=2,
                    cap_rounded=True,
                    joint_rounded=True,
                    fade_trail=True,
                    trail_length=lookback * 60,
                    current_time=int((now_utc - start).total_seconds()),
                )
            )

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="buses",
            data=records,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_radius="radius",
            # Small enough at city zoom to keep neighbouring buses apart; grows as you zoom in.
            radius_scale=0.4 if followed else 0.5,
            radius_min_pixels=1.8 if followed or is_country else 3.2,
            radius_max_pixels=8,
            stroked=True,
            get_line_color=hex_to_rgb(SURFACE),
            line_width_min_pixels=1,
            line_width_max_pixels=2,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 90],
        )
    )

    if not followed and not is_country:
        # Sized in metres: too small to draw at city zoom, readable from street level.
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="line_numbers",
                data=records,
                get_position="[lon, lat]",
                get_text="line",
                get_size=11,
                size_units='"meters"',
                size_max_pixels=14,
                get_color=hex_to_rgb(INK),
                get_pixel_offset=[0, -14],
                font_family=f'"{FONT_STACK}"',
                font_weight=600,
                character_set='"auto"',
            )
        )

    if followed:
        # The route goes over the other (grey) buses so it reads as one line,
        # and the followed line's buses go on top again.
        line_buses = [r for r in records if r["line_key"] == followed]
        layers += _route_layers(buses.loc[is_hl, ["gtfs_route_id", "line_ref"]])
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="buses_followed",
                data=line_buses,
                get_position="[lon, lat]",
                get_fill_color="color",
                get_radius=60,
                radius_min_pixels=10,
                radius_max_pixels=12,
                stroked=True,
                get_line_color=hex_to_rgb(INK),
                line_width_min_pixels=2,
                line_width_max_pixels=2,
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="headings",
                data=[r for r in line_buses if r["heading"]],
                get_position="[lon, lat]",
                get_text="arrow",
                get_size=14,
                get_angle="angle",
                get_color=hex_to_rgb(SURFACE),
                font_family=f'"{FONT_STACK}"',
                character_set='"auto"',
                pickable=False,
            )
        )
    return layers


def _route_layers(routes: pd.DataFrame) -> list[pdk.Layer]:
    """The followed line's route (both directions) along the streets, and its stops."""
    pairs = routes.dropna(subset=["gtfs_route_id"]).drop_duplicates("gtfs_route_id").head(4)
    shapes = street_shapes()
    paths, stops, ends = [], [], {}
    for rid, line_ref in zip(pairs["gtfs_route_id"], pairs["line_ref"], strict=False):
        try:
            shape = fetch_route_shape(int(rid))
        except StrideAPIError:
            shape = None
        street = shapes.path(line_ref) if shapes is not None else None
        if street:
            paths.append({"path": street})
        elif shape is not None and shape.is_drawable:
            paths.append({"path": shape.path})
        if shape is not None:
            lines = lines_at_stops(tuple(s["code"] for s in shape.stops if s.get("code")))
            total = len(shape.stops)
            # Both directions usually share their ends, at stops a street apart: name each once.
            for s in (shape.stops[0], shape.stops[-1]) if shape.stops else ():
                at = s["coordinates"]
                if all(abs(at[0] - e[0]) + abs(at[1] - e[1]) > 0.008 for e in ends):
                    ends[tuple(at)] = {"name": s["name"].split("/")[0], "coordinates": at}
            stops += [
                {
                    "coordinates": s["coordinates"],
                    "name": s["name"].split("/")[0],
                    "title_html": bilingual_text(s["name"], s.get("name_he")),
                    "to_html": f"Stop {s['seq']:,} of {total:,}"
                    + (f" · code {s['code']}" if s.get("code") else "")
                    + (
                        f" · +{s['minutes']:,} min from the start"
                        if s.get("minutes") is not None
                        else ""
                    ),
                    "info": f"Lines here: {lines[s['code']]}" if lines.get(s.get("code")) else "",
                }
                for s in shape.stops
            ]
    if not paths:
        return []
    return [
        pdk.Layer(
            "TextLayer",
            id="termini",
            data=list(ends.values()),
            get_position="coordinates",
            get_text="name",
            get_size=13,
            get_color=hex_to_rgb(INK),
            get_pixel_offset=[0, 18],
            background=True,
            get_background_color=hex_to_rgb(SURFACE, 235),
            background_padding=[6, 3, 6, 3],
            font_family=f'"{FONT_STACK}"',
            font_weight=600,
            character_set='"auto"',
        ),
        pdk.Layer(
            "PathLayer",
            id="route",
            data=paths,
            get_path="path",
            get_color=hex_to_rgb(HIGHLIGHT, 210),
            width_min_pixels=3,
            cap_rounded=True,
            joint_rounded=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="route_stops",
            data=stops,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(INK),
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=14,
            radius_min_pixels=3,
            radius_max_pixels=6,
            line_width_min_pixels=1,
            line_width_max_pixels=1.5,
            pickable=True,
        ),
        # Sized in metres, like the line numbers: names appear once you zoom in.
        pdk.Layer(
            "TextLayer",
            id="stop_names",
            data=stops,
            get_position="coordinates",
            get_text="name",
            get_size=14,
            size_units='"meters"',
            size_max_pixels=13,
            get_color=hex_to_rgb(INK),
            get_pixel_offset=[10, 0],
            get_text_anchor='"start"',
            font_family=f'"{FONT_STACK}"',
            font_weight=600,
            character_set='"auto"',
        ),
    ]


# ---------------------------------------------------------------------------
# Next buses at the stops near you
# ---------------------------------------------------------------------------


def _nearby_board(place: Place, here: dict | None, pings: pd.DataFrame) -> None:
    section(
        "Next buses near you",
        f"Lines stopping within {NEARBY_STOPS_RADIUS_M} m of you in the next "
        f"{NEARBY_WINDOW_MIN} minutes. Due times are from the timetable; “Live” is the bus's distance.",
    )
    if here is None:
        return
    day = israel_today()
    now = israel_now()
    try:
        stops = nearby_stops(place.lat, place.lon, day)
        if stops.empty:
            st.caption(f"There are no bus stops within {NEARBY_STOPS_RADIUS_M} m of you.")
            return
        rows = fetch_nearby_arrivals(
            tuple(int(i) for i in stops["id"]), day, now.floor("min") - pd.Timedelta(minutes=1)
        )
    except StrideAPIError as e:
        report_api_error(e, where="the timetable at stops near you")
        return
    names = english_names()
    board = nearby_departures_board(
        rows, (float(here["lat"]), float(here["lon"])), now, pings, names=names
    )
    if board.empty:
        nearest = stops.iloc[0]
        st.caption(
            f"No buses are scheduled at the {len(stops)} stops near you (nearest: "
            f"{iso(names.get(nearest['name'], nearest['name']))}, "
            f"{format_distance(nearest['dist_km'])}) in the next "
            f"{NEARBY_WINDOW_MIN} minutes."
        )
        return
    st.dataframe(
        board[["line", "to", "next", "live", "later", "stop", "walk", "operator"]],
        hide_index=True,
        width="stretch",
        height=min(460, 35 * len(board) + 38),
        column_config={
            "line": st.column_config.TextColumn("Line", width="small"),
            "to": st.column_config.TextColumn("To", width="medium"),
            "next": st.column_config.TextColumn(
                "Due",
                width="small",
                help="When the next bus is due at the stop, per the timetable.",
            ),
            "live": st.column_config.TextColumn(
                "Live",
                width="small",
                help="Where that bus is now, when we can see it: how far it "
                "still has to go along its route to the stop.",
            ),
            "later": st.column_config.TextColumn("Then", width="small"),
            "stop": st.column_config.TextColumn("Stop", width="medium"),
            "walk": st.column_config.TextColumn(
                "Walk", width="small", help="Straight-line distance."
            ),
            "operator": st.column_config.TextColumn("Operator", width="small"),
        },
    )
