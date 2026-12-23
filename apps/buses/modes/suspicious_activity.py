"""
Unusual delays (formerly "Suspicious Activity", still reachable at /suspicious):
flag unusual behaviour in live bus operations.

Checks run on the live vehicle feed (siri_vehicle_locations), the same data the
live map uses, fetched over the whole look-back window (see `unusual.py` for
the checks themselves):
    * Late start     – a ride that left its first stop well after its scheduled
                       start, or is still there well after it
    * Long stop      – a bus standing in one place mid-route for too long
    * Off-route      – a bus well away from its line's official GTFS shape,
                       on more than one recent ping (one noisy fix is ignored)

Each flagged bus's route is drawn on the map and named in the lists.

Missed trips are not checked yet: the live feed cannot be matched to the timetable.
"""

from __future__ import annotations

import logging

import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import PLACES, SURFACE, hex_to_rgb
from data_processor import bilingual_text, iso
from ui_components import (
    day_timetable,
    fetch_live_window,
    get_routes,
    israel_today,
    legend,
    map_deck,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
)
from unusual import (
    DELAY_WARNING_SEC,
    OFF_ROUTE_M,
    OFF_ROUTE_MIN_PINGS,
    WAIT_LIMIT_MIN,
    AnomalyType,
    detect_all,
)

log = logging.getLogger(__name__)

SEVERITY_LABEL = {"critical": "Large", "warning": "Moderate", "info": "Minor"}
SEVERITY_MARK = {"critical": "🟠", "warning": "🟡", "info": "⚪"}
TYPE_LABEL = {
    "delayed": "Late start",
    "off_route": "Off its route",
    "terminal_wait": "Long stop",
    "ahead": "Ahead of schedule",
    "bunched": "Bunched buses",
}
TYPE_COLOR = {
    "delayed": "#d28e05",
    "off_route": "#9887ef",
    "terminal_wait": "#00a888",
    "ahead": "#338ced",
    "bunched": "#e76624",
}
SCANNED_KEY = "delays_scanned"
LOOKBACK_DEFAULT_MIN = 20  # long enough for a stop of over WAIT_LIMIT_MIN to show up

EXPLAINER = (
    "This page compares live bus positions with the timetable and picks out buses that look "
    f"unusual: a bus that left its first stop more than {DELAY_WARNING_SEC // 60} minutes after "
    "its scheduled start (or is still waiting there), a bus that stands in one place mid-route "
    f"for over {WAIT_LIMIT_MIN} minutes, and a bus that is more than {OFF_ROUTE_M:.0f} m from "
    f"its line's published route on at least {OFF_ROUTE_MIN_PINGS} recent reports. Each "
    "flagged bus's route is drawn on the map. These are signals from public GPS data, which "
    "can be noisy: a diversion, roadworks or a driver break can look like a problem when it is "
    "not. Missed trips are not checked, because live rides cannot yet be matched to the "
    "timetable. The page also shows buses running ahead of their timetable (about 5 minutes "
    "or more early) and bunched buses: two buses on the same line seen within 2 minutes and "
    "800 m of each other."
)


@st.cache_resource(show_spinner=False, max_entries=2)
def _trip_index(day: str, version: str):
    """The day's timetable index (for the ahead-of-schedule check), built once."""
    loaded = day_timetable(day)
    return tp.build_index(loaded[0]) if loaded is not None else None


def render() -> None:
    page_intro(
        "Unusual delays",
        "Buses running late, stuck or off their route right now. Choose an area and press Scan.",
    )

    with st.form("suspicious", border=False):
        c_place, c_lookback, c_go = st.columns([2, 2, 0.8], vertical_alignment="bottom")
        place_name = c_place.selectbox(
            "Area",
            list(PLACES.keys()),
            key="susp_area",
            format_func=lambda x: "All of Israel" if PLACES[x].is_country else x,
        )
        lookback_min = c_lookback.slider(
            "Look back",
            10,
            60,
            LOOKBACK_DEFAULT_MIN,
            step=5,
            format="%d min",
            key="susp_lookback",
        )
        if c_go.form_submit_button("Scan", type="primary", width="stretch"):
            st.session_state[SCANNED_KEY] = True

    with st.expander("How a bus gets flagged"):
        st.markdown(EXPLAINER)

    if not st.session_state.get(SCANNED_KEY):
        st.info(
            "Nothing has been scanned yet. Choose an area and how far back to look, then press "
            "**Scan**. Results appear here as a map and a list of the buses concerned.",
            icon=":material/manage_search:",
        )
        return

    shapes = street_shapes()
    try:
        with st.spinner("Reading every bus report in the area…"):
            live, complete = fetch_live_window(place_name, lookback_min)
    except StrideAPIError as e:
        report_api_error(e, where="the live data")
        return

    now = pd.Timestamp.now(tz="UTC")
    day = israel_today()
    loaded = day_timetable(day)
    table, index = (loaded[0], _trip_index(day, loaded[0].version)) if loaded else (None, None)
    try:
        anomalies = detect_all(
            live, now - pd.Timedelta(minutes=lookback_min), shapes, now, table=table, index=index
        )
    except (KeyError, TypeError, ValueError):
        log.exception("delay analysis failed")
        st.warning("Couldn't check for delays just now. Try again in a minute.")
        return

    buses = live["vehicle"].nunique() if "vehicle" in live.columns else 0
    checked = f"Checked {buses:,} buses over the last {lookback_min} minutes."
    if not complete:
        checked += " The area was too busy to read every report, so some may be missed."
    st.caption(checked)

    if not anomalies:
        st.info(
            "No late or early buses, long stops, bunched buses or buses off their route were "
            f"found in this area in the last {lookback_min} minutes.",
            icon="✅",
        )
        return

    info = _line_info()
    by_type: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for a in anomalies:
        by_type[a.type_name] = by_type.get(a.type_name, 0) + 1
        by_severity[a.severity] = by_severity.get(a.severity, 0) + 1

    stat_tiles(
        [
            ("Buses flagged", f"{len(anomalies):,}", None),
            (
                "Large",
                f"{by_severity.get('critical', 0):,}",
                "Over 15 minutes late, or over 400 m off the route.",
            ),
            (
                "Moderate",
                f"{by_severity.get('warning', 0):,}",
                "5 to 15 minutes late, or 150 to 400 m off the route.",
            ),
            ("Minor", f"{by_severity.get('info', 0):,}", "Long stops mid-route."),
        ]
    )

    legend(
        "",
        [(TYPE_LABEL[t], c, "dot") for t, c in TYPE_COLOR.items()]
        + [("Route of a flagged bus", TYPE_COLOR["off_route"], "line")],
    )
    _anomaly_map(anomalies, info, place_name, shapes)

    delayed, offroute, waiting, ahead, bunched = st.tabs(
        [
            f"⏱️ Late starts ({by_type.get('delayed', 0):,})",
            f"🛣️ Off route ({by_type.get('off_route', 0):,})",
            f"🛑 Long stops ({by_type.get('terminal_wait', 0):,})",
            f"⏩ Ahead of schedule ({by_type.get('ahead', 0):,})",
            f"🚌 Bunched ({by_type.get('bunched', 0):,})",
        ]
    )

    with delayed:
        delayed_anomalies = [a for a in anomalies if a.type_name == "delayed"]
        if delayed_anomalies:
            _show_anomalies_table("Late starts", delayed_anomalies, info)
        else:
            st.info("No late starts found.", icon="✅")

    with offroute:
        if shapes is None:
            st.info(
                "Route shapes are still being built, so off-route checks start after the first build.",
                icon="ℹ️",
            )
        else:
            off_route = [a for a in anomalies if a.type_name == "off_route"]
            if off_route:
                st.caption(
                    f"Buses at least {OFF_ROUTE_M:.0f} m from their line's official route on "
                    f"{OFF_ROUTE_MIN_PINGS} or more recent reports. A detour or a road closure can cause this too."
                )
                _show_anomalies_table("Off route", off_route, info)
            else:
                st.info("No buses found off their route.", icon="✅")

    with waiting:
        waiting_anomalies = [a for a in anomalies if a.type_name == "terminal_wait"]
        if waiting_anomalies:
            _show_anomalies_table("Long stops", waiting_anomalies, info)
        else:
            st.info("No long stops found.", icon="✅")

    with ahead:
        ahead_anomalies = [a for a in anomalies if a.type_name == "ahead"]
        if table is None or index is None:
            st.info(
                "Today's timetable is still being prepared, so the ahead check is off.", icon="⏳"
            )
        elif ahead_anomalies:
            st.caption(
                "Buses about 5 minutes or more ahead of the timetable for the trip they are on "
                "(more than 30 minutes early is ignored as a data mismatch)."
            )
            _show_anomalies_table("Ahead of schedule", ahead_anomalies, info)
        else:
            st.info("No buses found running ahead of schedule.", icon="✅")

    with bunched:
        bunched_anomalies = [a for a in anomalies if a.type_name == "bunched"]
        if bunched_anomalies:
            st.caption(
                "Pairs of buses on the same line whose latest reports put them within 2 minutes "
                "and 800 m of each other — the classic sign of a line bunching up."
            )
            _show_anomalies_table("Bunched buses", bunched_anomalies, info)
        else:
            st.info("No bunched buses found.", icon="✅")


def _line_info() -> dict[int, dict]:
    """line_ref → line number and name, operator, and where it runs (English and Hebrew)."""
    routes = get_routes()
    if routes.empty:
        return {}
    r = routes.dropna(subset=["line_ref"]).drop_duplicates("line_ref", keep="last")
    return {
        int(ref): {
            "line": ln,
            "number": str(num or "").strip(),
            "operator": op,
            "from": fr,
            "to": to,
            "to_he": he,
        }
        for ref, ln, num, op, fr, to, he in zip(
            r["line_ref"],
            r["line_name"],
            r["route_short_name"],
            r["operator"],
            r["from_label"],
            r["to_label"],
            r["to_label_he"],
            strict=False,
        )
    }


def _route_text(line: dict) -> str:
    """'From Reading Terminal to Or Yehuda', from what's known."""
    fr, to = iso(line.get("from") or ""), iso(line.get("to") or "")
    if fr and to:
        return f"From {fr} to {to}"
    return f"To {to}" if to else ""


def _anomaly_map(anomalies: list[AnomalyType], info: dict, place_name: str, shapes) -> None:
    place = PLACES[place_name]
    rows = []
    for a in anomalies:
        if a.lat is None or a.lon is None:
            continue
        line = info.get(a.line_ref or -1, {})
        rows.append(
            {
                "lon": a.lon,
                "lat": a.lat,
                "color": hex_to_rgb(TYPE_COLOR[a.type_name], 230),
                "title_html": f"{line.get('line', 'Line ?')} · {bilingual_text(line.get('operator', ''))}",
                "to_html": _route_text(line) or "Route unknown",
                "info": "\n".join(
                    [
                        f"{TYPE_LABEL[a.type_name]} ({SEVERITY_LABEL[a.severity].lower()}): {a.description}",
                        f"Last report {a.timestamp:%H:%M}"
                        + (f" · vehicle {a.bus_id}" if a.bus_id else "")
                        if a.timestamp
                        else (f"Vehicle {a.bus_id}" if a.bus_id else ""),
                    ]
                ),
            }
        )

    # The route of every flagged bus, along the streets, in the colour of what was seen.
    routes = []
    seen: set[int] = set()
    for a in anomalies:
        if a.line_ref is None or a.line_ref in seen or shapes is None:
            continue
        seen.add(a.line_ref)
        path = shapes.path(a.line_ref)
        if not path:
            continue
        line = info.get(a.line_ref, {})
        routes.append(
            {
                "path": path,
                "color": hex_to_rgb(TYPE_COLOR[a.type_name], 150),
                "title_html": f"{line.get('line', 'Line ?')} · {bilingual_text(line.get('operator', ''))}",
                "to_html": _route_text(line),
                "info": "Route of a flagged bus",
            }
        )

    layers = [
        pdk.Layer(
            "PathLayer",
            id="flagged_routes",
            data=routes,
            get_path="path",
            get_color="color",
            width_min_pixels=2.5,
            cap_rounded=True,
            joint_rounded=True,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 110],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="unusual",
            data=rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=90,
            radius_min_pixels=6,
            radius_max_pixels=11,
            line_width_min_pixels=2,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 90],
        ),
    ]
    map_deck(
        layers,
        lat=place.lat,
        lon=place.lon,
        zoom=place.zoom,
        height=460,
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )


def _show_anomalies_table(title: str, anomalies: list[AnomalyType], info: dict) -> None:
    """Display what was found in a sortable table, with each bus's route."""
    section(title, f"{len(anomalies):,} found. Open a line to see its stops and live buses.")
    data = []
    for a in anomalies:
        line = info.get(a.line_ref or -1, {})
        number = line.get("number", "")
        data.append(
            {
                "Size": f"{SEVERITY_MARK.get(a.severity, '⚪')} {SEVERITY_LABEL.get(a.severity, '')}",
                "What we saw": a.description,
                "Line": line.get("line", "Line ?").removeprefix("Line "),
                "Route": _route_text(line) or "—",
                "Operator": iso(line.get("operator", "")) or "—",
                "Vehicle": a.bus_id or "—",
                "Last report": a.timestamp.strftime("%H:%M") if a.timestamp else "—",
                "Open": f"/lines?line={number}" if number else None,
            }
        )
    st.dataframe(
        pd.DataFrame(data),
        width="stretch",
        hide_index=True,
        column_config={
            "Route": st.column_config.TextColumn("Route", width="large"),
            "Open": st.column_config.LinkColumn("Line page", display_text="Open"),
        },
    )
