"""
Route planner (prototype): from A to B, the ways to go, and when you'd get there.

Two tabs share one set of inputs (where from, where to, when):

    * Trip options    – direct lines and rides with one change, from today's timetable,
                        each with when to leave, travel time, changes and walking, and the
                        route drawn along the streets.
    * Live traffic ETA – for the option you picked, when you'd really arrive: the live
                        buses on its lines say how far behind the timetable they are, and
                        that delay is added to the scheduled times.

It is a prototype: the timetable is the Ministry's, the delay comes from the buses'
own GPS reports (Open Bus Stride), and there is no road-traffic feed behind it. See
the README, "Route planner (prototype)".
"""

from __future__ import annotations

import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import INK, LEG_COLORS, LIVE_REFRESH_EVERY, SURFACE, hex_to_rgb
from data_processor import bilingual_text, esc, format_distance, latest_per_vehicle
from modes.route_explorer import _fit_view
from ui_components import (
    day_timetable,
    fetch_line_pings,
    israel_now,
    israel_today,
    legend,
    location_control,
    map_deck,
    page_intro,
    report_api_error,
    section,
    tooltip_html,
)

MAP_HEIGHT = 520
PICK_KEY = "rp_pick"
USE_HERE_KEY = "rp_use_here"
SAMPLE = ("Dizengoff Center", "Jerusalem Central Bus")  # direct and one-change options both exist
PROTOTYPE_NOTE = (
    "Prototype estimate. The delay is read from live buses' GPS reports and added to the "
    "timetable; it does not know about road traffic ahead of the bus."
)


def render() -> None:
    page_intro(
        "Route planner",
        "Pick where you're going from and to. See the ways to get there by bus, then when "
        "you'd arrive with live buses taken into account.",
    )
    st.badge("Prototype", icon=":material/science:", color="orange")
    day = israel_today()
    loaded = day_timetable(day)
    if loaded is None:
        st.warning(
            "Today's timetable store is still being built (it takes a few minutes after the "
            "first start of the day). Try again shortly.",
            icon="⏳",
        )
        return
    table, stops = loaded
    index = _index(day, table.version)

    origin, destination, depart_min = _inputs(stops)
    tabs = st.tabs(["Trip options", "Live traffic ETA"])
    options: list[tp.Option] = []
    if origin is not None and destination is not None:
        options = _options(day, table.version, origin, destination, depart_min)

    with tabs[0]:
        _options_tab(table, stops, origin, destination, options)
    with tabs[1]:
        _eta_tab(table, stops, index, options, origin, destination)


# ---------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False, max_entries=2)
def _index_for(day: str, version: str) -> tp.StopIndex:
    loaded = day_timetable(day)
    assert loaded is not None
    return tp.build_index(loaded[0])


def _index(day: str, version: str) -> tp.StopIndex:
    """The day's rows grouped by stop and trip (built once per timetable)."""
    with st.spinner("Indexing today's timetable…"):
        return _index_for(day, version)


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def _places(day: str, text: str) -> list[tp.Place]:
    loaded = day_timetable(day)
    return tp.search_places(loaded[1], text) if loaded else []


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def _plan(
    day: str, version: str, origin: tp.Place, destination: tp.Place, depart_min: int
) -> list[tp.Option]:
    loaded = day_timetable(day)
    if loaded is None:
        return []
    table, stops = loaded
    return tp.plan_trips(table, stops, _index_for(day, version), origin, destination, depart_min)


def _options(
    day: str, version: str, origin: tp.Place, destination: tp.Place, depart_min: int
) -> list[tp.Option]:
    with st.spinner("Looking through today's timetable…"):
        return _plan(day, version, _rounded(origin), _rounded(destination), depart_min)


def _rounded(place: tp.Place) -> tp.Place:
    """Round to ≈10 m so a GPS jitter doesn't change the cache key."""
    return tp.Place(place.label, round(place.lat, 4), round(place.lon, 4))


# ---------------------------------------------------------------------------
# Inputs: from, to, when
# ---------------------------------------------------------------------------


def _use_sample() -> None:
    st.session_state["rp_from_q"], st.session_state["rp_to_q"] = SAMPLE


def _inputs(stops: pd.DataFrame) -> tuple[tp.Place | None, tp.Place | None, int]:
    """The from/to pickers and the time; (A, B, minutes of the day to leave after)."""
    day = israel_today()
    here = None
    c_from, c_to, c_when = st.columns([1.35, 1.35, 1], gap="medium")
    with c_from.container(border=True):
        here = location_control("geo_planner")
        use_here = bool(here) and st.toggle(
            "Start from my location", value=True, key=USE_HERE_KEY
        )
        origin = (
            tp.Place("My location", float(here["lat"]), float(here["lon"]))
            if use_here
            else _place_picker("A · From", "rp_from", "a stop or town, in English or Hebrew", day)
        )
    with c_to.container(border=True):
        destination = _place_picker("B · To", "rp_to", "a stop or town, in English or Hebrew", day)
        st.button(
            "Try a sample trip",
            icon=":material/play_arrow:",
            on_click=_use_sample,
            width="stretch",
            help="Dizengoff Center, Tel Aviv to Jerusalem Central Bus Station",
        )
    with c_when.container(border=True):
        leave_now = st.radio("Leave", ["Now", "At a time"], horizontal=True, key="rp_when")
        now = israel_now()
        if leave_now == "Now":
            minute = now.hour * 60 + now.minute
            st.caption(f"From {tp.clock(minute)} today ({day}).")
        else:
            picked = st.time_input(
                "Time today", value=now.floor("15min").time(), key="rp_time", step=900
            )
            minute = picked.hour * 60 + picked.minute
    return origin, destination, minute


def _place_picker(label: str, key: str, hint: str, day: str) -> tp.Place | None:
    """A search box and, under it, what it found to pick from."""
    text = st.text_input(label, key=f"{key}_q", placeholder=hint)
    if not text.strip():
        return None
    found = _places(day, text)
    if not found:
        st.caption("No stop or town by that name today. Try a shorter word.")
        return None
    return st.selectbox(
        "Which one?",
        found,
        format_func=lambda p: p.label,
        key=f"{key}_pick",
        label_visibility="collapsed",
    )


# ---------------------------------------------------------------------------
# Tab 1: the options
# ---------------------------------------------------------------------------


def _line(table, route: int) -> str:
    return str(table.routes["route_short_name"].iat[route])


def _lines_text(table, option: tp.Option) -> str:
    return " → ".join(_line(table, leg.route) for leg in option.legs)


def _options_tab(
    table,
    stops: pd.DataFrame,
    origin: tp.Place | None,
    destination: tp.Place | None,
    options: list[tp.Option],
) -> None:
    if origin is None or destination is None:
        st.info(
            "Type a place for A and for B above, then pick one from the list. "
            "Or press **Try a sample trip**.",
            icon=":material/route:",
        )
        return
    if not options:
        st.info(
            f"No bus from {origin.label} to {destination.label} that leaves in the next "
            f"{tp.WAIT_MAX_MIN} minutes, direct or with one change. Try another time, or places "
            "nearer a bus stop (the planner looks within "
            f"{format_distance(tp.MAX_WALK_KM)} of each).",
            icon=":material/search_off:",
        )
        return

    section(
        f"{len(options)} way{'s' if len(options) != 1 else ''} to go",
        "By today's timetable, the first bus you can catch after walking to its stop. "
        "Walking is 5 km/h on streets a third longer than the straight line.",
    )
    frame = pd.DataFrame(
        {
            "Option": range(1, len(options) + 1),
            "Lines": [_lines_text(table, o) for o in options],
            "Leave": [tp.clock(o.leave_min) for o in options],
            "Bus leaves": [tp.clock(o.board_min) for o in options],
            "Arrive": [tp.clock(o.arrive_min) for o in options],
            "Travel time": [f"{o.travel_min} min" for o in options],
            "Changes": [o.transfers for o in options],
            "Walking": [format_distance(o.walk_km) for o in options],
        }
    ).set_index("Option")
    st.dataframe(frame, width="stretch")

    chosen = chosen_option(options)
    st.segmented_control(
        "Show on the map",
        list(range(len(options))),
        format_func=lambda i: f"Option {i + 1} · {_lines_text(table, options[i])}",
        key=PICK_KEY,
        default=0,
    )
    _steps(table, stops, chosen, origin, destination)
    _map(table, stops, chosen, origin, destination, live=None)


def chosen_option(options: list[tp.Option]) -> tp.Option:
    """The option picked in the segmented control (the first when none or a stale pick)."""
    pick = st.session_state.get(PICK_KEY)
    return options[pick] if isinstance(pick, int) and 0 <= pick < len(options) else options[0]


def _stop_name(stops: pd.DataFrame, s: int) -> str:
    row = stops.iloc[s]
    city = f", {row['city_en']}" if row["city_en"] else ""
    return f"{row['name_en']}{city}"


def _steps(
    table, stops: pd.DataFrame, option: tp.Option, origin: tp.Place, destination: tp.Place
) -> None:
    """The chosen option as numbered steps."""
    lines = []
    first = option.legs[0]
    lines.append(
        f"Walk {format_distance(option.walk_start_km)} from **{esc(origin.label)}** to "
        f"**{esc(_stop_name(stops, first.board_stop))}** "
        f"({tp.walk_min_exact(option.walk_start_km)} min), leaving at **{tp.clock(option.leave_min)}**."
    )
    for n, leg in enumerate(option.legs):
        n_stops = leg.alight_row - leg.board_row
        lines.append(
            f"Line **{esc(_line(table, leg.route))}** at **{tp.clock(leg.board_min)}**, "
            f"{n_stops} stop{'s' if n_stops != 1 else ''}, off at "
            f"**{esc(_stop_name(stops, leg.alight_stop))}** at **{tp.clock(leg.alight_min)}**."
        )
        if n + 1 < len(option.legs):
            nxt = option.legs[n + 1]
            wait = nxt.board_min - leg.alight_min
            lines.append(
                f"Change: walk {format_distance(option.walk_change_km)} to "
                f"**{esc(_stop_name(stops, nxt.board_stop))}** and wait for the next bus "
                f"({wait} min between the two)."
            )
    lines.append(
        f"Walk {format_distance(option.walk_end_km)} to **{esc(destination.label)}**, "
        f"arriving about **{tp.clock(option.arrive_min)}**."
    )
    with st.container(border=True):
        st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(lines)))


def _map(
    table,
    stops: pd.DataFrame,
    option: tp.Option,
    origin: tp.Place,
    destination: tp.Place,
    *,
    live: pd.DataFrame | None,
) -> None:
    """The ride(s) along the streets, the walks, A and B, and (on the live tab) the buses."""
    items = [
        (f"Line {_line(table, leg.route)}", LEG_COLORS[i % len(LEG_COLORS)], "line")
        for i, leg in enumerate(option.legs)
    ]
    items += [("Walk", INK, "line"), ("Where you get on and off", INK, "ring")]
    if live is not None:
        items.append(("Bus now (its delay)", INK, "dot"))
    legend("", items)

    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    layers: list[pdk.Layer] = []
    stop_dots, key_stops, fit = [], [], []
    for i, leg in enumerate(option.legs):
        rgb = hex_to_rgb(LEG_COLORS[i % len(LEG_COLORS)])
        path = tp.leg_path(table, stops, leg)
        fit += path
        layers.append(
            pdk.Layer(
                "PathLayer",
                id=f"leg_{i}",
                data=[{"path": path}],
                get_path="path",
                get_color=rgb + [230],
                width_min_pixels=5,
                cap_rounded=True,
                joint_rounded=True,
            )
        )
        rows = range(leg.board_row, leg.alight_row + 1)
        for r in rows:
            s = int(table.stop[r])
            where = {"coordinates": [float(lon[s]), float(lat[s])], "color": rgb}
            title = bilingual_text(stops["name_en"].iat[s], stops["name"].iat[s])
            row = {
                **where,
                "title_html": title,
                "to_html": f"Line {_line(table, leg.route)} · {tp.clock(table.minute[r])}",
                "info": "",
            }
            if r == leg.board_row:
                key_stops.append({**row, "info": "Get on here"})
            elif r == leg.alight_row:
                key_stops.append({**row, "info": "Get off here"})
            else:
                stop_dots.append(row)

    a_xy = [origin.lon, origin.lat]
    b_xy = [destination.lon, destination.lat]
    first, last = option.legs[0], option.legs[-1]
    walks = [
        [a_xy, [float(lon[first.board_stop]), float(lat[first.board_stop])]],
        [[float(lon[last.alight_stop]), float(lat[last.alight_stop])], b_xy],
    ]
    for n in range(len(option.legs) - 1):
        off, on = option.legs[n].alight_stop, option.legs[n + 1].board_stop
        walks.append([[float(lon[off]), float(lat[off])], [float(lon[on]), float(lat[on])]])
    layers.append(
        pdk.Layer(
            "PathLayer",
            id="walks",
            data=[{"path": w} for w in walks],
            get_path="path",
            get_color=hex_to_rgb(INK, 200),
            width_min_pixels=2,
        )
    )
    fit += [a_xy, b_xy]
    ends = [
        {"coordinates": xy, "title_html": bilingual_text(p.label), "to_html": role, "info": ""}
        for xy, p, role in ((a_xy, origin, "A · From"), (b_xy, destination, "B · To"))
    ]

    buses = []
    if live is not None and not live.empty:
        for r in live.itertuples():
            buses.append(
                {
                    "coordinates": [r.lon, r.lat],
                    "color": hex_to_rgb(LEG_COLORS[r.leg % len(LEG_COLORS)]),
                    "title_html": f"Line {r.line}",
                    "to_html": f"{r.delay_min:+.0f} min against its timetable",
                    "info": "On the trip you'd take" if r.mine else "Another bus on the line",
                    "label": f"{r.delay_min:+.0f}",
                }
            )
            fit.append([r.lon, r.lat])

    lat_c, lon_c, zoom = _fit_view(fit, height=MAP_HEIGHT)
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=stop_dots,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(SURFACE),
            get_line_color="color",
            stroked=True,
            get_radius=25,
            radius_min_pixels=2,
            radius_max_pixels=5,
            line_width_min_pixels=1.5,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="key_stops",
            data=key_stops,
            get_position="coordinates",
            get_fill_color="color",
            get_line_color=hex_to_rgb(INK),
            stroked=True,
            get_radius=40,
            radius_min_pixels=7,
            radius_max_pixels=9,
            line_width_min_pixels=3,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="ends",
            data=ends,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(INK),
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=50,
            radius_min_pixels=6,
            radius_max_pixels=8,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="end_labels",
            data=[{**e, "label": "A" if i == 0 else "B"} for i, e in enumerate(ends)],
            get_position="coordinates",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=14,
            get_pixel_offset=[0, -18],
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="buses",
            data=buses,
            get_position="coordinates",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=80,
            radius_min_pixels=8,
            radius_max_pixels=12,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            id="bus_labels",
            data=buses,
            get_position="coordinates",
            get_text="label",
            get_color=hex_to_rgb(INK),
            get_size=12,
            get_pixel_offset=[0, -16],
            character_set='"auto"',  # a JS expression: the string "auto", as in live_traffic.py
            outline_width=3,
            outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True},
        ),
    ]
    map_deck(
        layers,
        lat=lat_c,
        lon=lon_c,
        zoom=zoom,
        height=MAP_HEIGHT,
        key="rp_map_live" if live is not None else "rp_map",
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )


# ---------------------------------------------------------------------------
# Tab 2: live ETA
# ---------------------------------------------------------------------------


def _eta_tab(
    table,
    stops: pd.DataFrame,
    index: tp.StopIndex,
    options: list[tp.Option],
    origin: tp.Place | None,
    destination: tp.Place | None,
) -> None:
    if not options or origin is None or destination is None:
        st.info(
            "Pick A and B in the first tab's inputs above and choose an option; its live "
            "arrival time shows here.",
            icon=":material/schedule:",
        )
        return
    option = chosen_option(options)
    day = israel_today()
    _live_eta(day, table.version, option, origin, destination)


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _live_eta(
    day: str, version: str, option: tp.Option, origin: tp.Place, destination: tp.Place
) -> None:
    """The chosen option with the live delays applied; refreshes on its own."""
    loaded = day_timetable(day)
    if loaded is None:
        return
    table, stops = loaded
    index = _index_for(day, version)
    now = israel_now()
    st.badge("Prototype estimate", icon=":material/science:", color="orange")

    per_leg: list[pd.DataFrame] = []
    delays: list[tuple[float, str]] = []
    try:
        for leg in option.legs:
            route_id = int(table.routes["route_id"].iat[leg.route])
            pings = fetch_line_pings((route_id,), 15)
            mine = pings[pings["line_ref"] == route_id] if not pings.empty else pings
            latest = latest_per_vehicle(mine)
            buses = tp.bus_delays(table, index, leg.route, latest, "Asia/Jerusalem")
            per_leg.append(buses)
            delays.append(tp.leg_delay(leg, buses))
    except StrideAPIError as e:
        report_api_error(e, where="the buses on these lines")
        return

    eta = tp.live_arrival(table, index, option, delays, stops)
    _headline(eta, option)
    _leg_table(table, stops, option, eta)
    for leg_eta in eta.legs:
        if leg_eta.missed:
            st.warning(
                "On the live times you'd miss the change, so the second ride shown is the "
                "next bus on that line.",
                icon=":material/warning:",
            )
            break

    live_rows = []
    for i, (leg, buses) in enumerate(zip(option.legs, per_leg, strict=False)):
        for b in buses.itertuples():
            live_rows.append(
                {
                    "leg": i,
                    "line": _line(table, leg.route),
                    "lat": b.lat,
                    "lon": b.lon,
                    "delay_min": b.delay_min,
                    "mine": b.trip == leg.trip,
                }
            )
    live = pd.DataFrame(live_rows, columns=["leg", "line", "lat", "lon", "delay_min", "mine"])
    _map(table, stops, option, origin, destination, live=live)
    st.caption(
        f"Updated {now:%H:%M:%S}. {PROTOTYPE_NOTE} Buses report about once a minute, so a "
        "delay can be a minute or two old. Early buses are counted as on time."
    )


def _headline(eta: tp.LiveArrival, option: tp.Option) -> None:
    """Scheduled and live-adjusted arrival at B, side by side."""
    delta = round(eta.delta_min)
    c1, c2, c3 = st.columns(3)
    c1.metric("Scheduled arrival at B", tp.clock(eta.scheduled_arrive_min), border=True)
    c2.metric(
        "Live-adjusted arrival at B",
        tp.clock(eta.arrive_min),
        delta=f"{delta:+d} min" if delta else "on time",
        delta_color="inverse" if delta else "off",
        border=True,
        help="Scheduled arrival plus the delay of the live buses on your lines. Prototype estimate.",
    )
    c3.metric("Travel time (live)", f"{round(eta.arrive_min - option.leave_min)} min", border=True)


def _leg_table(table, stops: pd.DataFrame, option: tp.Option, eta: tp.LiveArrival) -> None:
    section("What the estimate rests on", "One row per ride; the delay is added to the timetable.")
    rows = []
    for leg, live in zip(option.legs, eta.legs, strict=False):
        rows.append(
            {
                "Line": _line(table, leg.route),
                "Scheduled": f"{tp.clock(leg.board_min)} → {tp.clock(leg.alight_min)}",
                "Live-adjusted": f"{tp.clock(live.board_min)} → {tp.clock(live.alight_min)}",
                "Delay applied": f"{live.delay_min:.0f} min",
                "Based on": live.basis + (" · next bus, change missed" if live.missed else ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if all(leg.basis == "timetable only" for leg in eta.legs):
        st.info(
            "No bus on these lines is reporting right now, so the live arrival equals the "
            "scheduled one. This is normal for trips well ahead, or for lines that run rarely.",
            icon=":material/sensors_off:",
        )

