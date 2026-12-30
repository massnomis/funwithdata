"""
Unusual delays (formerly "Suspicious Activity", still reachable at /suspicious):
flag unusual behaviour in live vehicle operations.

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

import i18n
import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import DEFAULT_PLACE, INK, PLACES, SURFACE, hex_to_rgb
from data_processor import bilingual_text, iso, vehicle_line, vehicle_matches
from ui_components import (
    area_option_label,
    current_lang,
    day_timetable,
    fetch_live_window,
    get_routes,
    israel_today,
    legend,
    map_deck,
    page_intro,
    report_api_error,
    scroll_marker,
    scroll_to_anchor,
    section,
    stat_tiles,
    street_shapes,
    tooltip_html,
    vehicle_prefs,
    vehicle_toggles,
)
from unusual import (
    DELAY_WARNING_SEC,
    OFF_ROUTE_M,
    OFF_ROUTE_MIN_PINGS,
    WAIT_LIMIT_MIN,
    AnomalyType,
    detect_all,
)

SEVERITY_LABEL = {"critical": "Major", "warning": "Moderate", "info": "Minor"}
SEVERITY_SIZE = {"critical": 13.0, "warning": 9.5, "info": 6.5}
TYPE_LABEL = {
    "delayed": "Late start",
    "off_route": "Off its route",
    "terminal_wait": "Long stop",
    "ahead": "Ahead of schedule",
    "bunched": "Bunched vehicles",
}
TYPE_COLOR = {
    "delayed": "#d28e05",
    "off_route": "#9887ef",
    "terminal_wait": "#00a888",
    "ahead": "#338ced",
    "bunched": "#e76624",
}
SCANNED_KEY = "delays_scanned"
SCAN_REQUESTED_KEY = "delays_scan_requested"
SCAN_AT_KEY = "delays_scanned_at"
LOOKBACK_DEFAULT_MIN = 20  # long enough for a stop of over WAIT_LIMIT_MIN to show up

EXPLAINER = (
    "Live GPS reports are compared with the timetable to flag unusual vehicles. These are clues, "
    "not proof: a diversion, roadworks or a driver break can look like a problem when it is "
    "not.\n\n"
    f"- **Late start:** left the first stop over {DELAY_WARNING_SEC // 60} minutes late, or is "
    "still waiting there.\n"
    f"- **Long stop:** standing in one place mid-route for over {WAIT_LIMIT_MIN} minutes.\n"
    f"- **Off its route:** more than {OFF_ROUTE_M:.0f} m from the line's published route on "
    f"{OFF_ROUTE_MIN_PINGS} or more recent reports.\n"
    "- **Ahead of schedule:** about 5 minutes or more early.\n"
    "- **Bunched vehicles:** same line, within 2 minutes and 800 m of each other.\n\n"
    "Missed trips are not checked, because live rides cannot yet be matched to the timetable."
)


@st.cache_resource(show_spinner=False, max_entries=2)
def _trip_index(day: str, version: str):
    """The day's timetable index (for the ahead-of-schedule check), built once."""
    loaded = day_timetable(day)
    return tp.build_index(loaded[0]) if loaded is not None else None


def _toggle_delay_inputs() -> None:
    st.session_state["delays_inputs_open"] = not bool(
        st.session_state.get("delays_inputs_open", False)
    )


def _delay_summary(place_name: str, lookback_min: int) -> None:
    """The one-line summary shown once a scan has results and the inputs are folded away."""
    inputs_open = bool(st.session_state.get("delays_inputs_open", False))
    with st.container(key="delay_summary"):
        c_text, c_button = st.columns([5.5, 1], vertical_alignment="center")
        c_text.markdown(f"**Unusual delays · {place_name} · last {lookback_min} min**")
        c_button.button(
            "Done" if inputs_open else "Change",
            key="delay_change",
            icon=":material/check:" if inputs_open else ":material/edit:",
            on_click=_toggle_delay_inputs,
            width="stretch",
        )


def render() -> None:
    page_intro(
        "Unusual delays",
        "Vehicles running late or early, standing too long, bunched together or off their route "
        "right now. Choose an area and press Scan.",
    )

    requested = bool(st.session_state.pop(SCAN_REQUESTED_KEY, False))
    with st.container(key="delay_inputs"):
        with st.form("suspicious", border=False):
            c_place, c_lookback, c_go = st.columns([2, 2, 0.8], vertical_alignment="bottom")
            place_names = list(PLACES.keys())
            place_name = c_place.selectbox(
                "Area",
                place_names,
                index=place_names.index(DEFAULT_PLACE) if DEFAULT_PLACE in place_names else 0,
                key="susp_area",
                format_func=area_option_label,
                filter_mode="fuzzy",
                help="Type to search, in English or Hebrew.",
            )
            lookback_min = c_lookback.slider(
                "How far back (minutes)",
                10,
                60,
                LOOKBACK_DEFAULT_MIN,
                step=5,
                format="%d min",
                key="susp_lookback",
            )
            submitted = c_go.form_submit_button("Scan", type="primary", width="stretch")
            scan_note = c_go.empty()
            if requested or submitted:
                scan_note.markdown(
                    "<div class='inline-status' role='status' aria-live='polite'>"
                    f"Scanning the last {lookback_min} minutes…</div>",
                    unsafe_allow_html=True,
                )
    if submitted:
        requested = True

    scanned = bool(st.session_state.get(SCANNED_KEY))
    inputs_open = bool(st.session_state.get("delays_inputs_open", False))
    if scanned and not requested:
        _delay_summary(place_name, lookback_min)
        if not inputs_open:
            st.html("<style>.st-key-delay_inputs{display:none;}</style>")

    lang = current_lang()
    with st.expander(i18n.t("vehicle_details", lang), expanded=False):
        prefs = vehicle_toggles(st, lang)
    with st.expander("How a vehicle gets flagged"):
        st.markdown(EXPLAINER)

    # One state at a time: not scanned -> scanning -> scanned (summary + results).
    status = st.empty()
    result_slot = st.empty()
    if not requested and not scanned:
        status.info(
            "Nothing has been scanned yet. Choose an area and how far back to look, then press "
            "**Scan**. Results appear here as a map and a list of the vehicles concerned.",
            icon=":material/manage_search:",
        )
        return
    just_scanned = bool(st.session_state.pop("delays_scroll", False))
    scroll_marker("delay_results")
    if requested:
        status.markdown(
            "<div class='map-skeleton' role='status' aria-live='polite'>"
            f"<b>Scanning the last {lookback_min} minutes…</b>"
            "<span>Reading every vehicle report in the area.</span>"
            "<span class='bar' aria-hidden='true'></span></div>",
            unsafe_allow_html=True,
        )
        result_slot.empty()

    shapes = street_shapes()
    try:
        live, complete = fetch_live_window(place_name, lookback_min)
    except StrideAPIError as e:
        status.empty()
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
    except (KeyError, TypeError, ValueError) as e:
        st.warning(f"Could not analyze data: {e}")
        return

    # Vehicle filters apply to the flagged list, map and counts alike;
    # unknown details are excluded while a filter is on.
    found = len(anomalies)
    if prefs["accessible_only"] or prefs["electric_only"]:
        anomalies = [
            a
            for a in anomalies
            if vehicle_matches(
                (a.details or {}).get("vehicle") or {},
                accessible_only=prefs["accessible_only"],
                electric_only=prefs["electric_only"],
            )
        ]
    buses = live["vehicle"].nunique() if "vehicle" in live.columns else 0
    if requested or not st.session_state.get(SCAN_AT_KEY):
        st.session_state[SCAN_AT_KEY] = f"{pd.Timestamp.now(tz='Asia/Jerusalem'):%H:%M}"
    st.session_state[SCANNED_KEY] = True
    status.empty()
    if requested:
        # Show the collapsed summary and the result on a clean rerun.
        st.session_state["delays_scroll"] = True
        st.rerun()
    checked = (
        f"Scanned at {st.session_state[SCAN_AT_KEY]} · {len(anomalies):,} vehicles flagged · "
        f"checked {buses:,} vehicles over the last {lookback_min} minutes."
    )
    if not complete:
        checked += " The area was too busy to read every report, so some may be missed."
    result_slot.markdown(f"**{checked}**")

    if not anomalies:
        if found and (prefs["accessible_only"] or prefs["electric_only"]):
            st.info(i18n.t("vehicle_filter_empty", lang), icon=":material/filter_alt_off:")
        else:
            st.info(
                "No late or early vehicles, long stops, bunched vehicles or vehicles off their route were "
                f"found in this area in the last {lookback_min} minutes.",
                icon="✅",
            )
        if just_scanned:
            scroll_to_anchor("delay_results")
        return

    info = _line_info()
    by_type: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for a in anomalies:
        by_type[a.type_name] = by_type.get(a.type_name, 0) + 1
        by_severity[a.severity] = by_severity.get(a.severity, 0) + 1

    stat_tiles(
        [
            ("Vehicles flagged", f"{len(anomalies):,}", None),
            (
                "Major",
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
        + [("Route of a flagged vehicle", TYPE_COLOR["off_route"], "line")],
    )
    legend(
        "Marker size = severity",
        [
            ("Major (largest)", INK, "dot sev-major"),
            ("Moderate", INK, "dot sev-mod"),
            ("Minor", INK, "dot sev-minor"),
        ],
    )
    _anomaly_map(anomalies, info, place_name, shapes)

    delayed, offroute, waiting, ahead, bunched = st.tabs(
        [
            f"⏱️ Late starts ({by_type.get('delayed', 0):,})",
            f"🛣️ Off its route ({by_type.get('off_route', 0):,})",
            f"🛑 Long stops ({by_type.get('terminal_wait', 0):,})",
            f"⏩ Ahead of schedule ({by_type.get('ahead', 0):,})",
            f"🚌 Bunched vehicles ({by_type.get('bunched', 0):,})",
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
                    f"Vehicles at least {OFF_ROUTE_M:.0f} m from their line's official route on "
                    f"{OFF_ROUTE_MIN_PINGS} or more recent reports. A detour or a road closure can cause this too."
                )
                _show_anomalies_table("Off its route", off_route, info)
            else:
                st.info("No vehicles found off their route.", icon="✅")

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
                "Vehicles about 5 minutes or more ahead of the timetable for the trip they are on "
                "(more than 30 minutes early is ignored as a data mismatch)."
            )
            _show_anomalies_table("Ahead of schedule", ahead_anomalies, info)
        else:
            st.info("No vehicles found running ahead of schedule.", icon="✅")

    with bunched:
        bunched_anomalies = [a for a in anomalies if a.type_name == "bunched"]
        if bunched_anomalies:
            st.caption(
                "Pairs of vehicles on the same line whose latest reports put them within 2 minutes "
                "and 800 m of each other — the classic sign of a line bunching up."
            )
            _show_anomalies_table("Bunched vehicles", bunched_anomalies, info)
        else:
            st.info("No bunched vehicles found.", icon="✅")
    if just_scanned:
        scroll_to_anchor("delay_results")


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
                "color": hex_to_rgb(TYPE_COLOR[a.type_name], 255),
                "radius": SEVERITY_SIZE.get(a.severity, 8.0),
                "title_html": f"{line.get('line', 'Line ?')} · {bilingual_text(line.get('operator', ''))}",
                "to_html": _route_text(line) or "Route unknown",
                "info": "\n".join(
                    [
                        f"{TYPE_LABEL[a.type_name]} ({SEVERITY_LABEL[a.severity].lower()}): {a.description}",
                        *(
                            [
                                vehicle_line(
                                    (a.details or {}).get("vehicle") or {}, current_lang()
                                )
                            ]
                            if vehicle_prefs()["details"]
                            and vehicle_line(
                                (a.details or {}).get("vehicle") or {}, current_lang()
                            )
                            else []
                        ),
                        f"Last report {a.timestamp:%H:%M}"
                        + (f" · vehicle {a.bus_id}" if a.bus_id else "")
                        if a.timestamp
                        else (f"Vehicle {a.bus_id}" if a.bus_id else ""),
                    ]
                ),
            }
        )

    # The route of every flagged vehicle, along the streets, in the colour of what was seen.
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
                "color": hex_to_rgb(TYPE_COLOR[a.type_name], 255),
                "title_html": f"{line.get('line', 'Line ?')} · {bilingual_text(line.get('operator', ''))}",
                "to_html": _route_text(line),
                "info": "Route of a flagged vehicle",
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
            highlight_color=[255, 255, 255, 255],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="unusual",
            data=rows,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius="radius",
            radius_units='"pixels"',
            radius_min_pixels=4,
            radius_max_pixels=16,
            line_width_min_pixels=2,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 255],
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
    """Display what was found in a sortable table, with each vehicle's route."""
    section(title, f"{len(anomalies):,} found. Open a line to see its stops and live vehicles.")
    data = []
    for a in anomalies:
        line = info.get(a.line_ref or -1, {})
        number = line.get("number", "")
        data.append(
            {
                "Severity": SEVERITY_LABEL.get(a.severity, ""),
                "What we saw": a.description,
                "Line": f"/lines?line={number}" if number else None,
                "Route": _route_text(line) or "—",
                "Operator": iso(line.get("operator", "")) or "—",
                "Vehicle": a.bus_id or "—",
                "Vehicle details": vehicle_line(
                    (a.details or {}).get("vehicle") or {}, current_lang()
                )
                if vehicle_prefs()["details"]
                else "",
                "Last report": a.timestamp.strftime("%H:%M") if a.timestamp else "—",
            }
        )
    frame = pd.DataFrame(data)
    if not frame["Vehicle details"].astype(bool).any():
        frame = frame.drop(columns=["Vehicle details"])
    st.dataframe(
        frame,
        width="stretch",
        hide_index=True,
        column_config={
            "Severity": st.column_config.TextColumn("Severity", width="small"),
            "What we saw": st.column_config.TextColumn("What we saw", width="large"),
            "Line": st.column_config.LinkColumn(
                "Line", display_text=r".*line=(.*)", width="small"
            ),
            "Route": st.column_config.TextColumn("Route", width="medium"),
            "Operator": st.column_config.TextColumn("Operator", width="small"),
            "Vehicle": st.column_config.TextColumn("Vehicle", width="small"),
            "Vehicle details": st.column_config.TextColumn(
                "Vehicle details", width="large"
            ),
            "Last report": st.column_config.TextColumn("Last report", width="small"),
        },
    )
