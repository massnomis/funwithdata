"""
Live map: every vehicle in the chosen area, coloured by speed, with a short trail
behind it. Click a vehicle (or pick a line) to follow that line.

"Near me" uses the visitor's own location: the buses around them and a
departures board for the stops within a short walk.

The data section is a fragment, so auto-refresh re-runs only the map and the
numbers, not the whole page. The map's starting view never changes between
refreshes, so a visitor's pan and zoom survive each update.
"""

from __future__ import annotations

import math

import altair as alt
import i18n
import pandas as pd
import pydeck as pdk
import streamlit as st
import traffic_speed
import trip_planner as tp
from api_client import (
    StrideAPIError,
    StrideServerError,
    StrideTimeoutError,
    StrideValidationError,
)
from config import (
    COUNTRY_LOOKBACK_MIN,
    DEFAULT_LOOKBACK_MIN,
    DEFAULT_PLACE,
    GRID,
    HIGHLIGHT,
    INK,
    INK_2,
    LEGACY_PLACE_NAMES,
    LIVE_ACTIVE_MAX_AGE_MIN,
    LIVE_REFRESH_EVERY,
    LIVE_STALE_NEWEST_MIN,
    LIVE_TAIL_MAX_AGE_MIN,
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
    RAIL_OPERATORS,
    bilingual_text,
    build_trails,
    bus_tooltip_fields,
    fleet_word,
    followed_line_lines,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    live_age_stats,
    nearby_departures_board,
    newest_ping_age_s,
    next_lookback_min,
    speed_band_index,
    speed_band_labels,
    vehicle_filter_mask,
    vehicle_line,
)
from ui_components import (
    FONT_STACK,
    area_option_label,
    current_lang,
    LIVE_NOTE,
    english_names,
    fetch_live_pings,
    fetch_live_pings_near,
    fetch_nearby_arrivals,
    fetch_route_shape,
    fetch_trip_schedules,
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
    require_wheel_modifier,
    rounded,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
    vehicle_prefs,
    vehicle_toggles,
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
/* Streamlit's transient header control says only "Stop"; on the live map it means this
   page's refresh loop, so name it clearly. The real pause control is in Map options. */
[data-testid="stApp"]:has(.st-key-live_page) [data-testid="stStatusWidget"] button {{ font-size: 0 !important; }}
[data-testid="stApp"]:has(.st-key-live_page) [data-testid="stStatusWidget"] button::after {{
    content: "Pause live updates"; font-size: .82rem; white-space: nowrap;
}}
.map-wait {{ display: grid; place-content: center; text-align: center; gap: .3rem; height: 560px;
             border: 1px solid {GRID}; border-radius: 10px; background: {SURFACE}; color: {INK_2}; }}
.map-wait b {{ color: {INK}; font-size: 1.15rem; }}
.speed-key {{ display: inline-flex; align-items: center; gap: .35rem; }}
.speed-key i {{ display: inline-block; border-radius: 50%; background: {INK_2}; }}
.st-key-live_map_wrap {{ position: relative; }}
.st-key-live_map_wrap .inmap-legend-slot {{ position: absolute; top: 12px; left: 12px; z-index: 8;
    max-width: calc(100% - 90px); pointer-events: none; }}
.st-key-live_map_wrap .inmap-legend-slot .stMarkdown,
.st-key-live_map_wrap .inmap-legend-slot [data-testid="stMarkdownContainer"] {{ margin: 0; }}
.live-table-hint {{ display: none; }}
@media (max-width: 640px) {{
  .st-key-live_bar div[data-testid="stHorizontalBlock"] {{ flex-direction: row; flex-wrap: wrap; gap: .6rem; }}
  /* Each home control gets its own full-width row: title, Use my location, Options. */
  .st-key-live_bar div[data-testid="stColumn"] {{ flex: 1 1 100%; width: 100%; min-width: 0; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(1) {{ order: 1; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(2) {{ order: 2; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(3) {{ order: 3; }}
  .st-key-live_bar div[data-testid="stColumn"]:nth-child(4) {{ order: 4; }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) .brand {{ display: none; }}
  .st-key-live_page :is(.maplibregl-ctrl-group, .mapboxgl-ctrl-group) button {{ width: 44px; height: 44px; }}
  .st-key-live_page .mapboxgl-ctrl-group {{ transform: translateX(-14px); }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) .st-key-mobile_nav {{ margin: 0; }}
  .st-key-live_page .page-title {{ font-size: 1.45rem; line-height: 1.2; margin: 0; padding: 0 0 .2rem 0; white-space: nowrap; }}
  .st-key-live_page .hero-number {{ font-size: 1.4rem; }}
  .st-key-live_page .hero-label {{ font-size: 1rem; }}
  .st-key-live_page .hero {{ gap: 0 .4rem; }}
  .st-key-live_page .hero-sub {{ font-size: .84rem; margin-bottom: .5rem; }}
  .st-key-live_bar .stPopover button, .st-key-live_bar .react-aria-ComboBox > [role="group"] {{ min-height: 42px; }}
  .st-key-live_page :is(.react-aria-ComboBox > [role="group"], .stPopover button) {{ min-height: 42px; }}
  [data-testid="stMainBlockContainer"]:has(.st-key-live_page) {{ padding-top: 1rem; }}
  .st-key-live_map_hint {{ display: none; }}
  /* Hidden and zero-height blocks above the map still take a flex gap each; drop those. */
  .st-key-live_map_stage > div:has(> .st-key-live_map_hint) {{ display: none; }}
  .st-key-live_map_wrap {{ gap: 0; }}
  /* Thinner legends on a phone: the full key sits in one collapsed expander. */
  .st-key-live_page .legend {{ gap: .25rem .8rem; font-size: .84rem; }}
  .st-key-live_follow div[data-testid="stHorizontalBlock"] {{ flex-direction: row; flex-wrap: wrap; gap: .6rem; }}
  .st-key-live_follow div[data-testid="stColumn"] {{ flex: 1 1 30%; width: auto; min-width: 0; }}
  .st-key-live_follow div[data-testid="stColumn"]:first-child {{ flex-basis: 100%; }}
  .st-key-live_follow div[data-testid="stColumn"]:nth-child(2),
  .st-key-live_follow div[data-testid="stColumn"]:nth-child(3),
  .st-key-live_follow div[data-testid="stColumn"]:nth-child(4) {{
      flex: 1 1 calc(50% - .3rem); }}
  .st-key-live_page [data-testid="stDeckGlJsonChart"],
  .st-key-live_page div:has(> [data-testid="stDeckGlJsonChart"]), .map-wait {{ height: 58vh !important; }}
  .st-key-live_page .st-key-live_map {{ height: 58vh !important; flex-basis: 58vh !important; }}
}}
@media (max-width: 480px) {{
  .live-table-hint {{ display: block; margin: .35rem 0 .55rem; color: {INK_2}; font-size: .82rem;
      max-width: calc(100% - 9.5rem); }}
  .st-key-live_page [data-testid="stExpanderDetails"] {{ padding-left: 8px; padding-right: 8px; }}
  .st-key-live_page .section-title {{
      font-size: 1.08rem; line-height: 1.25; margin: .6rem 0 .2rem 0; }}
}}
</style>
"""


def render() -> None:
    with st.container(key="live_page"):
        _render()


def _render() -> None:
    lang = current_lang()
    require_wheel_modifier()
    with st.container(key="live_bar"):
        # Same edges as the row below: these widths and those there add up to one grid.
        c_title, c_loc, c_options = st.columns([740, 202.4, 201.3], vertical_alignment="bottom")
    c_title.markdown(
        _PAGE_CSS + f"<h1 class='page-title'>{i18n.t('headline', lang)}</h1>",
        unsafe_allow_html=True,
    )
    with c_loc:
        here = location_control("geo_live", on_first_fix=_switch_to_near_me)
    options = c_options.popover(i18n.t("options", lang), icon=":material/tune:", width="stretch")
    # Visitor tasks first: on a phone the page menu hides Lines and the
    # Route planner behind one "Menu" button, so the two everyday tasks
    # also sit as visible links under the title, above the map.
    c_line, c_trip = st.columns(2)
    c_line.link_button(
        i18n.t("find_a_line", lang), "/lines", icon=":material/route:", width="stretch"
    )
    c_trip.link_button(
        i18n.t("plan_a_trip", lang), "/planner", icon=":material/alt_route:", width="stretch"
    )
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
    place_name = st.session_state.get("area", DEFAULT_PLACE)
    if place_name not in areas:
        place_name = DEFAULT_PLACE
    place = None
    if place_name == NEAR_ME:
        if here is not None:
            lat, lon = rounded(here)
            place = Place(NEAR_ME, lat, lon, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
    else:
        place = PLACES[place_name]
    if place is not None and place.is_country:
        options.segmented_control(
            i18n.t("show_the_last", lang),
            [COUNTRY_LOOKBACK_MIN],
            default=COUNTRY_LOOKBACK_MIN,
            format_func=lambda m: i18n.t("minutes_short", lang, m=m),
            disabled=True,
            key="mins_country",
            help=f"The whole-country view starts with the last {COUNTRY_LOOKBACK_MIN} minutes "
            "and widens on its own if the newest report country-wide is stale.",
        )
        lookback = COUNTRY_LOOKBACK_MIN
    else:
        lookback = (
            options.segmented_control(
                i18n.t("show_the_last", lang),
                LOOKBACK_CHOICES_MIN,
                default=DEFAULT_LOOKBACK_MIN,
                format_func=lambda m: i18n.t("minutes_short", lang, m=m),
                required=True,
                key="mins",
                help="Vehicles seen in this window. Longer windows draw longer trails. "
                "If the newest report in this area is stale, the window widens on its "
                "own and the page says so.",
            )
            or DEFAULT_LOOKBACK_MIN
        )
    paused = options.toggle(
        i18n.t("pause_live_updates", lang),
        value=False,
        key="pause_live",
        help=f"Stops the map refreshing every {LIVE_REFRESH_EVERY.rstrip('s')} seconds. "
        "Use Refresh now to update once.",
    )
    auto = not paused
    options.toggle(
        i18n.t("traffic_speed", lang),
        value=False,
        key="traffic_speed",
        help="Colour the map by how fast vehicles are moving, from their own GPS reports.\n\n"
        "- Each 300 m cell shows the median speed of moving vehicles in it.\n"
        "- Green is 30 km/h or more, amber 15–30, red under 15.\n"
        "- A prototype signal: vehicles at stops or lights count as stopped, and a cell needs "
        "at least 3 moving vehicles.",
    )
    vehicle_toggles(options, lang)
    options.button(
        i18n.t("reset_map_view", lang),
        icon=":material/center_focus_strong:",
        key="live_reset_view_options",
        on_click=_reset_map_view,
        width="stretch",
    )
    if place is None:  # near me before location is shared: the body shows the prompt
        place = Place(NEAR_ME, 0.0, 0.0, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)

    if auto:
        _live_auto(place, lookback)
    else:
        _live_manual(place, lookback)


def freshness_line(
    fetched_at: pd.Timestamp,
    newest_at: pd.Timestamp,
    lookback_min: int,
    paused: bool,
    typical_age_s: float | None = None,
    tail_n: int = 0,
    older_n: int = 0,
    widened: bool = False,
    lang: str = "en",
) -> str:
    """One plain line saying how old the positions are and when they update.

    It leads with the newest position's own time and measured age — never
    just the page-check time, which would make old positions look fresh.
    `typical_age_s` is the median age of the active vehicles only (latest
    report within LIVE_ACTIVE_MAX_AGE_MIN); vehicles not heard from for
    longer are counted separately, not folded into the headline. Wording
    lives in i18n.freshness_text (English unchanged, Hebrew behind the
    language toggle); the one-snapshot/one-clock rule is documented there.
    """
    newest_local = newest_at.tz_convert("Asia/Jerusalem")
    age_s = (fetched_at - newest_local).total_seconds()
    return i18n.freshness_text(
        newest_hms=f"{newest_local:%H:%M:%S}",
        age_s=age_s,
        checked_hms=f"{fetched_at:%H:%M:%S}",
        lookback_min=lookback_min,
        paused=paused,
        refresh_s=LIVE_REFRESH_EVERY.rstrip("s"),
        active_max_min=LIVE_ACTIVE_MAX_AGE_MIN,
        tail_max_min=LIVE_TAIL_MAX_AGE_MIN,
        typical_age_s=typical_age_s,
        tail_n=tail_n,
        older_n=older_n,
        widened=widened,
        lang=lang,
    )

def figures_basis(
    total_n: int,
    active_n: int,
    *,
    tail_n: int = 0,
    older_n: int = 0,
    stale: bool = False,
    lookback_min: int = LIVE_TAIL_MAX_AGE_MIN,
) -> str:
    """Which vehicles the figures under the map cover, in plain words.

    The headline counts only vehicles heard from in the last
    LIVE_ACTIVE_MAX_AGE_MIN minutes; the figures cover the wider set on the
    map (heard from within LIVE_TAIL_MAX_AGE_MIN, or every last-known
    vehicle in the widened window when the feed is stale). Naming both
    totals, and the split between them, stops the two numbers looking
    like a contradiction and lets the percentages be checked.
    """
    if stale:
        older = (
            f", including {older_n:,} not heard from in over "
            f"{LIVE_TAIL_MAX_AGE_MIN} min"
            if older_n
            else ""
        )
        return (
            f"Figures below cover all {total_n:,} last-known vehicles shown"
            f"{older} in the last {lookback_min} min window: these are last "
            f"known positions. The headline counts only the {active_n:,} "
            f"heard from in the last {LIVE_ACTIVE_MAX_AGE_MIN} min, "
            "so the two totals differ on purpose."
        )
    if total_n == active_n:
        return (
            f"Figures below cover the same {total_n:,} vehicles as the "
            f"headline: all heard from in the last {LIVE_ACTIVE_MAX_AGE_MIN} min."
        )
    split = (
        f": {active_n:,} heard from in the last {LIVE_ACTIVE_MAX_AGE_MIN} min, "
        f"plus {tail_n:,} last heard "
        f"{LIVE_ACTIVE_MAX_AGE_MIN}–{LIVE_TAIL_MAX_AGE_MIN} min ago"
        if tail_n
        else f". The headline counts only the {active_n:,} heard from in the "
        f"last {LIVE_ACTIVE_MAX_AGE_MIN} min"
    )
    left_out = (
        f" {older_n:,} not heard from in over {LIVE_TAIL_MAX_AGE_MIN} min "
        "are left out."
        if older_n
        else ""
    )
    return (
        f"Figures below cover all {total_n:,} vehicles shown, heard from in "
        f"the last {LIVE_TAIL_MAX_AGE_MIN} min{split}, "
        f"so the two totals differ on purpose.{left_out}"
    )


def basis_phrase(
    total_n: int, *, stale: bool = False, lookback_min: int = LIVE_TAIL_MAX_AGE_MIN
) -> str:
    """Short denominator for one figure's help text, matching figures_basis."""
    if stale:
        return (
            f"the {total_n:,} last-known vehicles "
            f"in the last {lookback_min} min window"
        )
    return (
        f"the {total_n:,} vehicles heard from "
        f"in the last {LIVE_TAIL_MAX_AGE_MIN} min"
    )


def stale_banner_text(
    newest_age_s: float,
    fetched_at: pd.Timestamp,
    lookback_min: int,
    country_wide: bool = False,
    lang: str = "en",
) -> str:
    """The explicit stale warning, with the measured newest-report age.

    Only a country-wide window can call the feed itself stalled; an area
    window says only that the newest report in this area is that old.
    """
    lead = i18n.t(
        "stale_country" if country_wide else "stale_area",
        lang,
        age=i18n.age_text(newest_age_s, lang),
    )
    return lead + i18n.t(
        "stale_rest",
        lang,
        checked=_num(f"{fetched_at:%H:%M:%S}", lang),
        m=_num(lookback_min, lang),
    )


def _num(value: object, lang: str) -> str:
    """Numbers and times keep reading left-to-right inside a Hebrew sentence."""
    return i18n.ltr(value) if lang == "he" else str(value)


def _why_quiet(now: pd.Timestamp, lang: str = "en") -> str:
    """The likely reason there are no vehicles, for this hour of this day."""
    if now.hour >= 23 or now.hour < 5:
        return i18n.t("why_night", lang)
    if (now.weekday() == 4 and now.hour >= 16) or (now.weekday() == 5 and now.hour < 18):
        return i18n.t("why_shabbat", lang)
    return i18n.t("why_normal", lang)


def empty_feed_text(lookback_min: int, fetched_at: pd.Timestamp, lang: str = "en") -> str:
    """Feed answered, area quiet: say so, never blame the feed."""
    return i18n.t(
        "quiet",
        lang,
        m=_num(lookback_min, lang),
        checked=_num(f"{fetched_at:%H:%M:%S}", lang),
        why=_why_quiet(fetched_at, lang),
    )


def feed_failed_text(
    err: StrideAPIError,
    checked_at: pd.Timestamp,
    last_success_at: pd.Timestamp | None = None,
    paused: bool = False,
    lang: str = "en",
) -> str:
    """Feed failed: what kind, when checked, when it last worked."""
    if isinstance(err, StrideTimeoutError):
        lead = i18n.t("failed_timeout", lang)
    elif isinstance(err, StrideServerError):
        lead = i18n.t("failed_server", lang)
    else:
        lead = i18n.t("failed_other", lang)
    checked = _num(f"{checked_at:%H:%M:%S}", lang)
    text = i18n.t("failed_checked", lang, lead=lead, checked=checked)
    if last_success_at is not None:
        text += i18n.t("failed_last", lang, at=_num(f"{last_success_at:%H:%M:%S}", lang))
    else:
        text += i18n.t("failed_never", lang)
    if not paused:
        text += i18n.t("failed_again", lang, s=_num(LIVE_REFRESH_EVERY.rstrip("s"), lang))
    return text


def _base_map(place: Place, here: dict | None) -> None:
    """The map with no vehicles on it, so a quiet or failed feed never leaves a blank page."""
    map_deck(
        you_are_here_layers(here),
        lat=place.lat,
        lon=place.view_lon or place.lon,
        zoom=place.zoom,
        height=MAP_HEIGHT,
        key=_current_map_key(),
        on_select="rerun",
    )


def _feed_failed(err: StrideAPIError, place: Place, here: dict | None) -> None:
    if isinstance(err, StrideValidationError):
        report_api_error(err, where="live vehicle positions")
        return
    lang = current_lang()
    raw_last = st.session_state.get("_live_last_success_at")
    try:
        last_success = pd.Timestamp(raw_last) if raw_last else None
    except (TypeError, ValueError):
        last_success = None
    st.warning(
        feed_failed_text(
            err,
            israel_now(),
            last_success,
            paused=bool(st.session_state.get("pause_live", False)),
            lang=lang,
        ),
        icon=":material/warning:",
    )
    st.button(i18n.t("retry_now", lang), icon=":material/refresh:", key="live_retry")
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
    lang = current_lang()
    here = my_location()
    areas = [NEAR_ME, *PLACES]
    with st.container(key="live_follow"):
        c_count, c_area, c_follow, c_filter = st.columns(
            [330, 230, 380, 180], vertical_alignment="bottom"
        )
    area_choice = c_area.selectbox(
        i18n.t("area", lang),
        areas,
        index=_area_index(areas) if place.name not in areas else areas.index(place.name),
        format_func=area_option_label,
        filter_mode="fuzzy",
        key="area",
        on_change=_sync_area_query_param,
        help=i18n.t("area_help", lang),
    )
    if area_choice != place.name:
        if area_choice == NEAR_ME:
            if here is None:
                place = Place(NEAR_ME, 0.0, 0.0, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
            else:
                lat, lon = rounded(here)
                place = Place(NEAR_ME, lat, lon, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
        else:
            place = PLACES[area_choice]
    if place.name == NEAR_ME:
        if here is None:
            st.info(
                i18n.t("use_location_prompt", lang),
                icon=":material/near_me:",
            )
            return
        if place.lat == 0.0 and place.lon == 0.0:
            lat, lon = rounded(here)
            place = Place(NEAR_ME, lat, lon, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
    near_me = place.name == NEAR_ME
    # Only the first load of a view shows the placeholder: later refreshes keep the map in place.
    view = f"{place.name}|{lookback}"
    waiting = st.empty()
    if st.session_state.get("_live_view") != view:
        waiting.markdown(
            f"<div class='map-wait' role='status'><b>{i18n.t('loading_live', lang)}</b>"
            f"<span>{i18n.t('loading_live_sub', lang)}</span><span class='bar'></span></div>",
            unsafe_allow_html=True,
        )
    # Adaptive look-back: start at the chosen window and widen (20, then 30
    # minutes) only while it is empty or the newest report in this scope is
    # stale, so last known positions show instead of an empty map. Each
    # width is its own shared-cache entry, so this stays one fetch per width
    # per cache window however many visitors watch.
    chosen_lookback = lookback
    try:
        while True:
            if near_me:
                pings, fetched_at, truncated = fetch_live_pings_near(
                    place.lat, place.lon, lookback
                )
            else:
                pings, fetched_at, truncated = fetch_live_pings(place.name, lookback)
            newest_age_s = newest_ping_age_s(pings, fetched_at.tz_convert("UTC"))
            wider = next_lookback_min(lookback, newest_age_s)
            if wider is None:
                break
            lookback = wider
    except StrideAPIError as e:
        waiting.empty()
        _feed_failed(e, place, here)
        return
    # Remember the last successful check in this session so a later
    # feed failure can say when it last worked (fetched_at is the
    # query-start stamp of that successful fetch).
    st.session_state["_live_last_success_at"] = fetched_at.isoformat()
    widened = lookback > chosen_lookback
    waiting.empty()
    st.session_state["_live_view"] = view
    if truncated:
        if place.is_country:
            st.warning(
                "The live feed hit its row cap, so the oldest reports in this window are "
                "missing and the count below is short. The newest reports are shown, so "
                "the map is as current as the feed allows.",
                icon="⚠️",
            )
        else:
            st.warning(
                "The live feed hit its row cap, so the oldest reports in this window are missing. "
                "The count below is short. Shorten the look-back for a complete picture.",
                icon="⚠️",
            )

    buses = latest_per_vehicle(pings)
    if buses.empty:
        st.info(
            empty_feed_text(lookback, fetched_at, lang),
            icon=":material/info:",
        )
        # Still show where "here" is: the base map and, if shared, your position.
        _base_map(place, here)
        if near_me:
            _nearby_board(place, here, pings)
        return

    now_utc = pd.Timestamp.now(tz="UTC")
    fetched_utc = fetched_at.tz_convert("UTC")
    catalog = line_catalog()
    prefs = vehicle_prefs()
    # A followed line's buses stay visible (marked) even when the
    # vehicle filters would hide them; they are not counted below.
    followed_key = st.session_state.get(LINE_KEY, ALL_LINES)
    outside_ids: set[str] = set()
    if followed_key != ALL_LINES and (prefs["accessible_only"] or prefs["electric_only"]):
        mask_all = vehicle_filter_mask(
            buses,
            accessible_only=prefs["accessible_only"],
            electric_only=prefs["electric_only"],
        )
        outside_ids = {
            str(v)
            for v in buses.loc[~mask_all & (_line_keys(buses) == followed_key), "vehicle"]
        }
    # Ages are as of the check (query start), matching the freshness line.
    buses = _decorate(
        buses, fetched_utc, pings, lookback, catalog,
        prefs=prefs, outside_ids=outside_ids, lang=lang,
    )
    pings = pings.assign(line_key=_line_keys(pings))
    stats = live_age_stats(buses, fetched_utc)
    stale = stats.newest_age_s is not None and stats.newest_age_s > LIVE_STALE_NEWEST_MIN * 60
    if stale:
        st.warning(
            stale_banner_text(
                stats.newest_age_s, fetched_at, lookback, place.is_country, lang
            ),
            icon=":material/warning:",
        )
    # The map, figures and table show active + tail vehicles. Anything not
    # heard from in over LIVE_TAIL_MAX_AGE_MIN is dropped — unless the
    # newest report in scope is stale, when those last known positions are
    # the point of the widened window and stay, faded hardest.
    full_buses = buses
    if not stale:
        buses = buses[buses["age_s"] <= LIVE_TAIL_MAX_AGE_MIN * 60].reset_index(drop=True)
    # Vehicle filters (AND-combined, unknown excluded) apply to the map,
    # the lists and every count below. Freshness above stays the feed's
    # own, unfiltered. Kept followed-line buses ride along for the map
    # only, marked in their tooltip and captioned under the headline.
    shown_all = buses
    mask = vehicle_filter_mask(
        shown_all,
        accessible_only=prefs["accessible_only"],
        electric_only=prefs["electric_only"],
    )
    buses = shown_all[mask].reset_index(drop=True)
    kept = (
        shown_all[~mask & shown_all["vehicle"].astype(str).isin(outside_ids)]
        if outside_ids
        else shown_all.iloc[0:0]
    )
    map_buses = (
        pd.concat([buses, kept], ignore_index=True) if not kept.empty else buses
    )
    stats_shown = live_age_stats(buses, fetched_utc)

    # ---- Headline ---------------------------------------------------------
    if place.is_country:
        where = "across Israel"
    elif near_me:
        where = f"within {NEAR_ME_RADIUS_KM:g} km of you"
    else:
        where = f"around {place.name}"
    per_line_all = _per_line(shown_all)
    per_line = _per_line(buses) if not buses.empty else per_line_all.iloc[0:0]
    map_key = _current_map_key()
    _apply_map_click(set(per_line["line_key"]) | {followed_key}, map_key)
    labels = _line_labels(per_line)
    for key, label in _line_labels(per_line_all).items():
        labels.setdefault(key, label)  # a followed line stays selectable

    # ---- Headline, area, "follow a line" and filters in one toolbar row -----
    with c_filter.popover(i18n.t("filter", lang), icon=":material/filter_list:", width="stretch"):
        shown, filtered = line_filters(per_line, "lf")
        if filtered:
            st.caption(f"{len(shown):,} of {len(per_line):,} lines match. " + LIVE_NOTE)
    options = [ALL_LINES, *shown["line_key"].tolist()]
    current = st.session_state.get(LINE_KEY, ALL_LINES)
    if current not in options and current in labels:
        options.append(current)  # a bus you tapped stays followed even if the filters skip it
    if current not in options:
        st.session_state[LINE_KEY] = ALL_LINES
    followed = c_follow.selectbox(
        i18n.t("follow_a_line", lang),
        options,
        format_func=lambda k: labels[k],
        key=LINE_KEY,
        help=i18n.t("follow_a_line_help", lang),
    )
    highlight = followed != ALL_LINES
    # Headline count and "typically" age cover active vehicles only (latest
    # report within LIVE_ACTIVE_MAX_AGE_MIN); the older tail is named
    # separately in the freshness line instead of inflating either figure.
    if highlight:
        line_buses = buses.loc[buses["line_key"] == followed]
        headline = live_age_stats(line_buses, fetched_utc)
    else:
        line_buses = buses
        headline = stats_shown
    updated = freshness_line(
        fetched_at,
        full_buses["recorded_at_time"].max(),
        lookback,
        paused=bool(st.session_state.get("pause_live", False)),
        typical_age_s=headline.typical_age_s,
        tail_n=headline.tail,
        older_n=headline.older,
        widened=widened,
        lang=lang,
    )
    with c_count:
        if highlight:
            row = per_line_all.loc[per_line_all["line_key"] == followed].iloc[0]
            hero(
                f"{headline.active:,}",
                f"{fleet_word(line_buses, headline.active)} on {row['line_name'].lower()}, "
                f"{iso(row['operator'])}, heard from in the last "
                f"{LIVE_ACTIVE_MAX_AGE_MIN} min",
                updated,
            )
            for line in followed_line_lines(line_buses, headline):
                st.caption(line)
        else:
            hero(
                f"{headline.active:,}",
                f"{fleet_word(buses, headline.active)} {where}, heard from in "
                f"the last {LIVE_ACTIVE_MAX_AGE_MIN} min",
                updated,
            )
        if not kept.empty:
            st.caption(i18n.t("vehicle_kept_visible", lang, n=f"{len(kept):,}"))

    if map_buses.empty:
        # Plain empty state: the feed answered, the filters hid it all.
        st.info(i18n.t("vehicle_filter_empty", lang), icon=":material/filter_alt_off:")
        _base_map(place, here)
        if near_me:
            _nearby_board(place, here, pings)
        return

    # ---- Map and figures ----------------------------------------------------
    with st.container(key="live_stage"):
        with st.container(key="live_map_stage"):
            with st.container(key="live_map_hint"):
                c_note, c_reset = st.columns([5, 1], vertical_alignment="center")
                c_note.caption(i18n.t("drag_hint", lang))
                c_reset.button(
                    i18n.t("reset_view", lang),
                    key="live_reset_view",
                    icon=":material/center_focus_strong:",
                    on_click=_reset_map_view,
                    width="stretch",
                )
            layers = _map_layers(
                pings,
                map_buses,
                followed if highlight else None,
                place.is_country,
                place.zoom,
                lookback,
                now_utc,
            )
            if st.session_state.get("traffic_speed"):
                grid = traffic_speed.speed_grid(buses)
                if grid.empty:
                    st.caption(
                        "Traffic speed needs at least 3 moving vehicles in a 300 m cell — not enough "
                        "here yet."
                    )
                else:
                    rows = [
                        {
                            "lon": float(r.lon),
                            "lat": float(r.lat),
                            "color": list(r.color),
                            "title_html": f"~{r.kmh:.0f} km/h",
                            "to_html": f"Median speed of {int(r.n)} moving vehicles",
                            "info": "Traffic speed from vehicles · prototype",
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
                            opacity=1.0,
                        )
                    ] + layers
                    st.caption(
                        "Traffic speed from vehicles (solid discs): green fast ≥30 km/h, "
                        "amber 15–30, red slow under 15 "
                        "(median of moving vehicles in each 300 m cell, at least 3 vehicles)."
                    )
            layers += you_are_here_layers(here)
            lat, lon, zoom = place.lat, place.view_lon or place.lon, place.zoom
            if highlight and not place.is_country:
                # From the route, not the buses, so the view holds still between refreshes.
                paths = [layer.data for layer in layers if layer is not None and layer.id == "route"]
                points = [p for rows in paths for r in rows for p in r["path"]]
                lat, lon, zoom = _fit(points) if points else (lat, lon, zoom)
            with st.container(key="live_map_wrap"):
                st.markdown(
                    "<div class='inmap-legend-slot'>"
                    f"<div class='inmap-legend' role='group' "
                    f"aria-label='{i18n.t('map_key', lang)}'>"
                    f"<span>{i18n.t('colour_is_operator', lang)}</span>"
                    f"<span class='speed-dots'><b>{i18n.t('speed', lang)}</b>"
                    "<i style='width:5px;height:5px;background:#d63b3b' aria-hidden='true'></i>"
                    "<i style='width:7px;height:7px;background:#ef8a4c' aria-hidden='true'></i>"
                    "<i style='width:9px;height:9px;background:#8cc63f' aria-hidden='true'></i>"
                    "<i style='width:11px;height:11px;background:#0f7a45' aria-hidden='true'></i>"
                    f"{i18n.t('stopped_to_fast', lang)}</span>"
                    f"<span>{i18n.t('fainter_older', lang)}</span>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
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
                    key=map_key,
                    on_select="rerun",
                )
            # Normal compositing always; pin alpha itself carries report age.
            st.html("<style>.st-key-live_page #deckgl-overlay { mix-blend-mode: normal; }</style>")
            _map_key(map_buses, followed if highlight else None, here)

            if near_me:
                _nearby_board(place, here, pings)

        with st.container(key="live_kpis_stage"):
            moving_share, typical = trend_figures(buses)
            moving_n = int((buses["velocity"] >= SPEED_BANDS[0].upper_kmh).sum())
            total_n = len(buses)
            # Every figure names its denominator: these tiles cover the wider
            # map set, not the headline's last-5-minutes count.
            section(
                f"All lines {where}",
                figures_basis(
                    total_n,
                    stats_shown.active,
                    tail_n=stats_shown.tail,
                    older_n=stats_shown.older,
                    stale=stale,
                    lookback_min=lookback,
                ),
            )
            basis = basis_phrase(total_n, stale=stale, lookback_min=lookback)
            sample_note = (
                f"Small sample: only {total_n:,} vehicles in view. "
                if 0 < total_n < MIN_TREND_BUSES
                else ""
            )
            share_help = sample_note + (
                f"Of {basis}, the share going faster than "
                f"{SPEED_BANDS[0].upper_kmh:g} km/h; "
                "the rest are at stops, lights or terminals."
            )
            if pd.isna(typical):
                speed_value = "—"
                speed_help = sample_note + f"None of {basis} is moving right now."
            else:
                speed_value = f"{typical:.0f} km/h"
                speed_help = sample_note + (
                    f"Median speed of the {moving_n:,} vehicles that are moving, "
                    f"out of {basis}."
                )
            if total_n == 0 or pd.isna(moving_share):
                share_value = "—"
                share_help = "No vehicles in view right now."
            else:
                share_value = f"{moving_share:.0%}"
            stat_tiles(
                [
                    (
                        "Lines running",
                        f"{buses['line_key'].nunique():,}",
                        f"Distinct lines among {basis}.",
                    ),
                    (
                        f"Share moving now ({moving_n:,} of {total_n:,})",
                        share_value,
                        share_help,
                    ),
                    (
                        "Typical vehicle speed",
                        speed_value,
                        speed_help,
                    ),
                    (
                        "Operators",
                        f"{buses['operator'].nunique():,}",
                        f"Operators among {basis}.",
                    ),
                ]
            )

    # ---- Rankings -----------------------------------------------------------
    c_lines, c_ops = st.columns(2, gap="large")
    with c_lines:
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
        section(
            "Top 10 lines",
            "Vehicles per line, out of "
            f"{basis_phrase(len(buses), stale=stale, lookback_min=lookback)} "
            f"({int(top_lines['buses'].sum()):,} of {len(buses):,} shown).",
        )
        hbar_chart(
            top_lines,
            label="label",
            value="buses",
            value_title="Vehicles on the road",
            tooltip=[
                alt.Tooltip("label:N", title="Line"),
                alt.Tooltip("buses:Q", title="Vehicles", format=","),
            ],
            value_labels=True,
        )
    with c_ops:
        section(
            "Vehicles by operator",
            "Who is running "
            f"{basis_phrase(len(buses), stale=stale, lookback_min=lookback)}.",
        )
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
            value_title="Vehicles on the road",
            keep_order=True,
            colors={op: OPERATOR_COLORS.get(op, OTHER_OPERATOR_COLOR) for op in ops_df["operator"]},
            tooltip=[
                alt.Tooltip("operator:N", title="Operator"),
                alt.Tooltip("buses:Q", title="Vehicles", format=","),
            ],
            value_labels=True,
        )

    with st.expander(
        f"All 1 {fleet_word(buses, 1)} as a table"
        if len(buses) == 1
        else f"All {len(buses):,} {fleet_word(buses, len(buses))} as a table"
    ):
        # On demand only: a collapsed expander still builds and sends
        # every row on each 15-second refresh, for a table most visitors
        # never open. The toggle persists across refreshes.
        if not st.toggle(
            "Load the table",
            key="live_table_show",
            help="Loads every vehicle as rows. Off by default so the live "
            "refresh stays light.",
        ):
            st.caption(
                "The full table loads only when you ask, so the automatic "
                "live refresh stays light."
            )
        else:
            table = buses.sort_values(["line_num", "line", "operator"]).assign(
                to_text=lambda d: [
                    bilingual_text(a, b) for a, b in zip(d["to_label"], d["to_label_he"], strict=False)
                ],
                operator_text=lambda d: d["operator"].map(iso),
                speed=lambda d: d["velocity"].round().astype(int),
            )
            cols = ["line_name", "vehicle", "speed", "operator_text", "service", "to_text", "age"]
            if prefs["details"] and table["vehicle_text"].astype(bool).any():
                cols.insert(2, "vehicle_text")
            table = table[cols]
            st.markdown(
                "<div class='live-table-hint'>"
                "<div>Swipe sideways for type, heading and last report →</div>"
                f"<div>Scroll for all {len(buses):,} ↓</div>"
                "</div>",
                unsafe_allow_html=True,
            )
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
                        "Speed",
                        format="%d",
                        min_value=0,
                        max_value=100,
                        width="small",
                        help="Speed in km/h, from the vehicle's latest GPS report.",
                    ),
                    "age": st.column_config.TextColumn("Last report"),
                    "vehicle": st.column_config.TextColumn("Vehicle #", width="small"),
                    "vehicle_text": st.column_config.TextColumn("Vehicle details", width="large"),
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
    lang = current_lang()
    you = [("You", INK, "ring")] if here else []
    if followed and not buses.loc[buses["line_key"] == followed].empty:
        sample = buses.loc[buses["line_key"] == followed].iloc[0]
        legend(
            "",
            [
                (f"{sample['line_name']}, arrow shows its heading", HIGHLIGHT, "bus"),
                ("Route (solid: GTFS street shape; dashed: geometry missing, schematic)", HIGHLIGHT, "line"),
                ("Stop", INK, "dot"),
                ("Other vehicles", MUTED, "dot"),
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
    # The compact key over the map already says colour = operator and
    # size/colour = speed, so the full operator + speed lists start
    # collapsed: on a phone they otherwise wrap over several lines and
    # push the figures down. One tap opens them, on any screen size.
    with st.expander(i18n.t("map_key_full", lang), expanded=False):
        legend(
            i18n.t("operator", lang),
            [(family, color, "dot") for family, _, color in OPERATOR_FAMILIES]
            + [(i18n.t("other_operators", lang), OTHER_OPERATOR_COLOR, "dot"),
               (i18n.t("routes_gtfs", lang), MUTED, "line")]
            + you,
        )
        sizes = "".join(
            f"<span class='speed-key'><i style='width:{px}px;height:{px}px;"
            f"background:{band.color}' aria-hidden='true'></i>{label}</span>"
            for px, label, band in zip(
                (5, 8, 11, 14), speed_band_labels(), SPEED_BANDS, strict=True
            )
        )
        st.markdown(
            f"<div class='legend'><span class='title'>{i18n.t('speed', lang)}</span>{sizes}</div>",
            unsafe_allow_html=True,
        )
    st.caption(i18n.t("tap_vehicle_caption", lang))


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
    *,
    prefs: dict | None = None,
    outside_ids: set | None = None,
    lang: str = "en",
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
    show_vehicle = True if prefs is None else bool(prefs.get("details", True))
    tip = bus_tooltip_fields(
        buses, now_utc, pings, lookback,
        show_vehicle=show_vehicle, lang=lang, outside_filter_ids=outside_ids,
    )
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
        age_s=age_s,
        vehicle_text=[
            vehicle_line(rec, lang) if show_vehicle else ""
            for rec in buses.to_dict("records")
        ],
        band=speed_band_index(velocity),
        **{col: tip[col].to_numpy() for col in ("title_html", "to_html", "info")},
    )


_UNIT = {"Train": "train", "Light rail": "tram", "Cable car": "cabin"}


MIN_TREND_BUSES = 10  # below this, the KPI help says the sample is small


def trend_figures(buses: pd.DataFrame) -> tuple[float, float]:
    """Share of vehicles moving (0-1) and the median speed of those moving (km/h, NaN if none)."""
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
        if unit == "bus" and row.operator in RAIL_OPERATORS:
            unit = "vehicle"
        plural = unit if row.n == 1 else ("buses" if unit == "bus" else unit + "s")
        labels[row.line_key] = f"{row.line_name} · {iso(row.operator)} ({row.n:,} {plural})"
    return labels


def _current_map_key() -> str:
    """The map widget key. Resetting the view bumps the revision so the chart remounts."""
    rev = int(st.session_state.get("live_map_rev", 0))
    return MAP_KEY if rev == 0 else f"{MAP_KEY}_{rev}"


def _reset_map_view() -> None:
    st.session_state["live_map_rev"] = int(st.session_state.get("live_map_rev", 0)) + 1


def _apply_map_click(options: set[str], map_key: str) -> None:
    """Turn a click on a vehicle into 'follow this line' (before the selectbox exists)."""
    state = st.session_state.get(map_key)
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


def _decluttered_line_labels(records: list[dict], zoom: float, cell_px: float = 56.0) -> list[dict]:
    """Keep at most one line-number label per ~56px map cell, so the labels stay readable.

    Every vehicle marker is still drawn; only the extra labels inside a crowded cell are dropped.
    """
    if not records:
        return []
    px_per_deg = 256.0 * (2.0**zoom) / 360.0
    cell_lon = cell_px / px_per_deg
    cell_lat = cell_lon / max(0.2, math.cos(math.radians(32.0)))
    kept: dict[tuple[int, int], dict] = {}
    for rec in records:
        key = (int(math.floor(rec["lat"] / cell_lat)), int(math.floor(rec["lon"] / cell_lon)))
        if key not in kept:
            kept[key] = rec
    return list(kept.values())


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
        # One neutral colour: the dots carry the company, the lines only show where buses run.
        # Strong enough to read over the dark street map (at 85 they were lost among the streets).
        color = hex_to_rgb(MUTED, 40 if followed else 170)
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
            width_min_pixels=2,
            width_max_pixels=4,
            cap_rounded=True,
            joint_rounded=True,
        )
    ]


def age_alpha(age_s: float) -> int:
    """Pin alpha by report age: the one meaning-carrying translucency
    on this map (legend: fainter = older report). Full strength to
    2 min, about half by the active limit, about a quarter by the
    tail limit, a faint floor beyond that for last known positions
    when the newest report in scope is stale. Choropleth/heat fills
    (traffic discs) stay solid; only bus pins fade, and only by age.
    """
    if age_s <= 120:
        frac = 1.0
    elif age_s <= LIVE_ACTIVE_MAX_AGE_MIN * 60:
        frac = 1.0 - 0.45 * (age_s - 120) / (LIVE_ACTIVE_MAX_AGE_MIN * 60 - 120)
    elif age_s <= LIVE_TAIL_MAX_AGE_MIN * 60:
        span = (LIVE_TAIL_MAX_AGE_MIN - LIVE_ACTIVE_MAX_AGE_MIN) * 60
        frac = 0.55 - 0.30 * (age_s - LIVE_ACTIVE_MAX_AGE_MIN * 60) / span
    else:
        frac = 0.15
    return int(255 * frac)


def _map_layers(
    pings: pd.DataFrame,
    buses: pd.DataFrame,
    followed: str | None,
    is_country: bool,
    zoom: float,
    lookback: int,
    now_utc: pd.Timestamp,
) -> list[pdk.Layer | None]:
    # Across the country the lines are too many to draw, so buses stay where they report.
    shapes = None if is_country else street_shapes()
    if shapes is not None:
        buses = _on_lines(buses, shapes)
        pings = _on_lines(pings, shapes)
    # Pin alpha carries report age and nothing else (fainter = older
    # report, in the legend); colour is operator/highlight, size speed.
    ages_s = buses["age_s"] if "age_s" in buses.columns else pd.Series(0, index=buses.index)
    if followed:
        is_hl = buses["line_key"] == followed
        colors = [
            [*(_HIGHLIGHT_RGB if h else _MUTED_RGB)[:3], age_alpha(a)]
            for h, a in zip(is_hl, ages_s, strict=True)
        ]
    else:
        is_hl = pd.Series(False, index=buses.index)
        colors = [
            [*_OPERATOR_RGB.get(op, _OTHER_OPERATOR_RGB)[:3], age_alpha(a)]
            for op, a in zip(buses["operator"], ages_s, strict=True)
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
        # Trails only for vehicles actually drawn (older ones are dropped
        # from the map in normal operation; see _live_body).
        trail_pings = pings[pings["vehicle"].isin(set(buses["vehicle"]))]
        if followed:
            trail_pings = trail_pings[trail_pings["line_key"] == followed]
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
            radius_min_pixels=4.0 if followed or is_country else 5.5,
            radius_max_pixels=15,
            stroked=True,
            get_line_color=hex_to_rgb(SURFACE),
            line_width_min_pixels=1,
            line_width_max_pixels=2,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 255],
        )
    )

    if not followed and not is_country and zoom >= 12:
        # A compact pill behind the line number keeps the label legible over the dark basemap.
        labels = _decluttered_line_labels(records, zoom)
        if labels:
            layers.append(
                pdk.Layer(
                    "TextLayer",
                    id="line_numbers",
                    data=labels,
                    get_position="[lon, lat]",
                    get_text="line",
                    get_size=12,
                    size_units='"pixels"',
                    get_color=hex_to_rgb(INK),
                    get_pixel_offset=[0, -15],
                    background=True,
                    get_background_color=hex_to_rgb(SURFACE, 215),
                    background_padding=[4, 2, 4, 2],
                    font_family=f'"{FONT_STACK}"',
                    font_weight=600,
                    character_set='"auto"',
                )
            )

    if is_country and not followed and not buses.empty:
        # Across the country individual labels are unreadable: group nearby buses into
        # ~15 km cells and draw a labelled count for each cluster.
        cell = 0.15
        clustered = (
            buses.assign(
                glat=(buses["lat"] / cell).round() * cell,
                glon=(buses["lon"] / cell).round() * cell,
            )
            .groupby(["glat", "glon"], as_index=False)
            .agg(
                n=("line", "size"),
                line_count=("line_key", "nunique"),
                sample=("line", lambda s: ", ".join(sorted({str(x) for x in s if str(x).strip()})[:4])),
            )
        )
        clusters = [
            {
                "lon": float(r.glon),
                "lat": float(r.glat),
                "n": int(r.n),
                "count": str(int(r.n)),
                "size": 3000 + min(int(r.n), 400) * 120,
                "title_html": f"{int(r.n)} vehicles in this area",
                "to_html": f"{int(r.line_count)} lines · {r.sample}"
                + ("…" if int(r.line_count) > 4 else ""),
                "info": "Cluster of vehicles at the country-wide zoom. Zoom in for line numbers.",
            }
            for r in clustered.itertuples()
        ]
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="bus_clusters",
                data=clusters,
                get_position="[lon, lat]",
                get_fill_color=hex_to_rgb("#9c9c9c", 120),
                get_line_color=hex_to_rgb(INK, 200),
                stroked=True,
                get_radius="size",
                radius_min_pixels=13,
                radius_max_pixels=30,
                line_width_min_pixels=1,
                pickable=True,
            )
        )
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="cluster_counts",
                data=clusters,
                get_position="[lon, lat]",
                get_text="count",
                get_size=13,
                size_units='"pixels"',
                get_color=hex_to_rgb(INK),
                get_alignment_baseline='"center"',
                get_text_anchor='"middle"',
                font_family=f'"{FONT_STACK}"',
                font_weight=700,
                character_set='"auto"',
                pickable=False,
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
                radius_min_pixels=13,
                radius_max_pixels=16,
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
    """The followed line's route (both directions) and its stops.

    Solid only where a GTFS street shape exists; a direction with geometry
    missing is a dashed schematic through its stops, never a normal line."""
    pairs = routes.dropna(subset=["gtfs_route_id"]).drop_duplicates("gtfs_route_id").head(4)
    shapes = street_shapes()
    paths, schematic, stops, ends = [], [], [], {}
    for rid, line_ref in zip(pairs["gtfs_route_id"], pairs["line_ref"], strict=False):
        try:
            shape = fetch_route_shape(int(rid))
        except StrideAPIError:
            shape = None
        street = shapes.path(line_ref) if shapes is not None else None
        if street:
            paths.append({"path": street, "geometry": "gtfs_shape"})
        elif shape is not None and shape.is_drawable:
            schematic += [
                {"path": d, "geometry": "missing"}
                for d in tp.dashed(shape.path, dash_m=70.0, gap_m=50.0)
            ]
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
    if not paths and not schematic:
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
            get_background_color=hex_to_rgb(SURFACE, 255),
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
            get_color=hex_to_rgb(HIGHLIGHT, 255),
            width_min_pixels=3,
            cap_rounded=True,
            joint_rounded=True,
        ),
        pdk.Layer(
            "PathLayer",
            id="route_schematic",
            data=schematic,
            get_path="path",
            get_color=hex_to_rgb(HIGHLIGHT, 170),
            width_min_pixels=3,
            cap_rounded=True,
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
# Next arrivals at the stops near you
# ---------------------------------------------------------------------------


def _nearby_board(place: Place, here: dict | None, pings: pd.DataFrame) -> None:
    section(
        "Next arrivals near you",
        f"Lines stopping within {NEARBY_STOPS_RADIUS_M} m of you in the next "
        f"{NEARBY_WINDOW_MIN} minutes. Due times are from the timetable; “Expected” and "
        "“Live” come from the vehicle's last report.",
    )
    if here is None:
        return
    day = israel_today()
    now = israel_now()
    try:
        stops = nearby_stops(place.lat, place.lon, day)
        if stops.empty:
            st.caption(
                f"No stops within {NEARBY_STOPS_RADIUS_M} m, or no arrivals in the next "
                f"{NEARBY_WINDOW_MIN} minutes."
            )
            return
        rows = fetch_nearby_arrivals(
            tuple(int(i) for i in stops["id"]), day, now.floor("min") - pd.Timedelta(minutes=1)
        )
    except StrideAPIError as e:
        report_api_error(e, where="the timetable at stops near you")
        return
    names = english_names()
    prefs = vehicle_prefs()
    lang = current_lang()
    if not pings.empty:
        pings = pings[
            vehicle_filter_mask(
                pings,
                accessible_only=prefs["accessible_only"],
                electric_only=prefs["electric_only"],
            )
        ]
    board = nearby_departures_board(
        rows,
        (float(here["lat"]), float(here["lon"])),
        now,
        pings,
        names=names,
        schedules=fetch_trip_schedules(rows, pings),
        lang=lang,
    )
    if board.empty:
        nearest = stops.iloc[0]
        st.caption(
            f"No vehicles are scheduled at the {len(stops)} stops near you (nearest: "
            f"{iso(names.get(nearest['name'], nearest['name']))}, "
            f"{format_distance(nearest['dist_km'])}) in the next "
            f"{NEARBY_WINDOW_MIN} minutes."
        )
        return
    board_cols = ["line", "to", "next", "expected", "live", "later", "stop", "walk", "operator"]
    if prefs["details"] and "vehicle" in board.columns and board["vehicle"].astype(bool).any():
        board_cols.insert(5, "vehicle")
    st.dataframe(
        board[board_cols],
        hide_index=True,
        width="stretch",
        height=min(460, 35 * len(board) + 38),
        column_config={
            "line": st.column_config.TextColumn("Line", width="small"),
            "to": st.column_config.TextColumn("To", width="medium"),
            "next": st.column_config.TextColumn(
                "Due",
                width="small",
                help="When the next vehicle is due at the stop, per the timetable.",
            ),
            "expected": st.column_config.TextColumn(
                "Expected",
                width="small",
                help="Our estimate of when the live vehicle really gets here, from where "
                "it last reported and how slow its trip has been. Buses only.",
            ),
            "live": st.column_config.TextColumn(
                "Live",
                width="small",
                help="Where that vehicle is now, when we can see it: how far it "
                "still has to go along its route to the stop.",
            ),
            "later": st.column_config.TextColumn("Then", width="small"),
            "stop": st.column_config.TextColumn("Stop", width="medium"),
            "walk": st.column_config.TextColumn(
                "Walk", width="small", help="Straight-line distance."
            ),
            "operator": st.column_config.TextColumn("Operator", width="small"),
            "vehicle": st.column_config.TextColumn("Vehicle details", width="large"),
        },
    )
