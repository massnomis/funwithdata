"""
Busiest corridors: from the planned timetable, which stop-to-stop corridors
carry the most buses, and which stops (and, nationally, which cities) see the
most service, for the whole country or around a city.

Reads the national timetable that gtfs_timetable.py precomputes once a day,
so any area and any time window answers instantly. Until that store exists
(a minute or two after a fresh start), cities fall back to asking the Stride
API stop by stop.
"""

from __future__ import annotations

import logging

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st
from api_client import StrideAPIError
from config import PLACES, SURFACE, VOLUME_RAMP, hex_to_rgb
from data_processor import bilingual_text, iso, volume_colors
from ui_components import (
    CORRIDOR_RADIUS_KM,
    area_option_label,
    corridor_view,
    corridor_view_from_api,
    day_timetable,
    hbar_chart,
    hero,
    israel_today,
    map_deck,
    page_intro,
    ramp_legend,
    report_api_error,
    section,
    stat_tiles,
    tooltip_html,
)

_LOG = logging.getLogger(__name__)

AREAS = list(PLACES)  # "All of Israel" first, then the cities
API_MAX_WINDOW_HOURS = 3  # only for the slow fallback
COUNTRY_MAP_SEGMENTS = (
    25_000  # the country map draws this many of the busiest corridors (inc. intercity)
)
CITY_MAP_SEGMENTS = 20_000  # a city never has this many; effectively "all"
COUNTRY_MAP_STOPS = 150
HOURS = [f"{h:02d}:00" for h in range(25)]  # one time format everywhere: HH:MM, 24-hour


def render() -> None:
    page_intro(
        "Busiest corridors",
        "Where scheduled service is densest: the busiest cities, stops and corridors — the "
        "links between neighbouring stops — for any area and time window.",
    )

    with st.form("corridors", border=False):
        c_area, c_time, c_go = st.columns([2, 2.6, 0.8], vertical_alignment="bottom")
        place_name = c_area.selectbox(
            "Area", AREAS, key="cor_area", format_func=area_option_label,
            filter_mode="fuzzy", help="Type to search, in English or Hebrew.",
        )
        t0, t1 = c_time.select_slider(
            "Time of day", options=HOURS, value=("07:00", "09:00"), key="cor_hours"
        )
        h0, h1 = int(t0[:2]), int(t1[:2])
        c_go.form_submit_button("Show", type="primary", width="stretch")

    if h1 <= h0:
        h1 = min(h0 + 1, 24)
        h0 = h1 - 1
    place = PLACES[place_name]
    day = israel_today()
    loaded = day_timetable(day)

    if loaded is not None:
        with st.spinner("Counting every scheduled vehicle…"):
            data = corridor_view(
                place_name,
                day,
                h0,
                h1,
                COUNTRY_MAP_SEGMENTS if place.is_country else CITY_MAP_SEGMENTS,
            )
    elif place.is_country:
        st.info(
            "Today's national timetable is still being prepared. It is ready a minute or two "
            "after the site starts; meanwhile, pick a city.",
            icon="⏳",
        )
        return
    else:
        if h1 - h0 > API_MAX_WINDOW_HOURS:
            h1 = h0 + API_MAX_WINDOW_HOURS
            st.caption(
                f"Showing {h0:02d}:00–{h1:02d}:00 (windows are capped at "
                f"{API_MAX_WINDOW_HOURS} hours while the national timetable loads)."
            )
        try:
            with st.spinner(
                f"Counting every scheduled vehicle at every stop around {place_name}. "
                "This can take up to 20 seconds."
            ):
                data = corridor_view_from_api(place_name, day, h0, h1)
        except StrideAPIError as e:
            report_api_error(e, where="the timetable")
            return

    if not data or data["stops"].empty:
        st.info("No vehicles are scheduled here in that window.", icon="🌙")
        return

    segments, stops, cities = data["segments"], data["stops"], data["cities"]
    window = f"between {h0:02d}:00 and {h1:02d}:00 today"
    if place.is_country:
        hero(
            f"{data['trips']:,}",
            "vehicle trips across Israel",
            f"Scheduled {window}, on {data['lines']:,} lines.",
        )
    else:
        hero(
            f"{data['trips']:,}",
            f"vehicle trips pass through central {place_name}",
            f"Scheduled {window}, within {CORRIDOR_RADIUS_KM:g} km of the centre.",
        )

    top_stop = stops.iloc[0]
    top_seg = segments.iloc[0] if not segments.empty else None
    stop_where = (
        f"{top_stop['name']}, {top_stop['city']}"
        if place.is_country and top_stop["city"]
        else top_stop["name"]
    )
    stat_tiles(
        [
            (
                "Stops served",
                f"{len(stops):,}",
                f"Stops with at least one scheduled vehicle in this window ({window}).",
            ),
            ("Lines in window", f"{data['lines']:,}", f"Scheduled {window}."),
            (
                "Busiest stop",
                f"{top_stop['per_hour']:,.0f} vehicles/hour",
                f"{stop_where} · vehicles/hour scheduled in this window.",
            ),
            (
                "Busiest corridor",
                (
                    f"{top_seg['per_hour']:,.0f} vehicles/hour"
                    if top_seg is not None
                    else "No corridor"
                ),
                (
                    f"{top_seg['from_name']} to {top_seg['to_name']} · "
                    "vehicles/hour scheduled in this window."
                    if top_seg is not None
                    else "No stop-to-stop corridor is scheduled in this window."
                ),
            ),
        ]
    )
    st.caption("Vehicles/hour are scheduled vehicles per hour in the selected window.")

    # Only GTFS street-shape geometry is drawn. A segment with geometry
    # missing carries path=None (never a straight stop-to-stop line), so
    # it is counted and labelled below instead of drawn as a street.
    drawn = segments[segments["path"].notna()] if "path" in segments else segments
    missing_geometry = (
        int((segments["geometry"] != "gtfs_shape").sum())
        if "geometry" in segments else 0
    )

    if cities is not None and place.is_country:
        c_cities, c_stops = st.columns(2, gap="small")
        with c_cities:
            section("Busiest cities", "Scheduled vehicle trips per hour that stop there.")
            top = cities.head(10)
            hbar_chart(
                top,
                label="city",
                value="per_hour",
                value_title="Vehicle trips per hour",
                label_limit=170,
                tick_count=4,
                tooltip=[
                    alt.Tooltip("city:N", title="City"),
                    alt.Tooltip("per_hour:Q", title="Vehicle trips per hour", format=",.1f"),
                ],
            )
        with c_stops:
            _busiest_stops_chart(stops, with_city=True)
        _segments_table(segments, with_city=True)
    else:
        c_stops, c_segs = st.columns(2, gap="small")
        with c_stops:
            _busiest_stops_chart(stops, with_city=False)
        with c_segs:
            _segments_table(segments, with_city=False)

    # The map comes last, so the figures and charts are already on screen if its tiles
    # stall. It gets a labelled loading state and a retry path of its own.
    section(
        "Map of the busiest corridors",
        "Colour and width show scheduled vehicles per hour: red = few, green = many. "
        "Lines follow GTFS street shapes (geometry: gtfs_shape)."
        + (
            f" Geometry missing for {missing_geometry:,} of {len(segments):,} "
            "corridors: those are not drawn, rather than shown as straight "
            "schematic lines."
            if missing_geometry else ""
        ),
    )
    ramp_legend(
        "Scheduled vehicles per hour",
        f"few \u00b7 {drawn['per_hour'].min():g}" if not drawn.empty else "few \u00b7 0",
        f"many \u00b7 {drawn['per_hour'].max():,.0f}" if not drawn.empty else "many \u00b7 0",
        VOLUME_RAMP,
    )
    map_height = 680 if place.is_country else 580
    map_slot = st.empty()
    map_slot.markdown(
        f"<div class='map-skeleton' role='status' aria-live='polite' "
        f"style='height:{map_height}px'>"
        "<b>Loading the busiest-corridors map…</b>"
        "<span>The stats and charts above are already ready.</span>"
        "<span class='bar' aria-hidden='true'></span></div>",
        unsafe_allow_html=True,
    )
    try:
        with map_slot.container():
            with st.spinner("Drawing the busiest-corridors map…"):
                _corridor_map(place_name, drawn, stops, (h0, h1))
    except Exception:
        _LOG.exception("Busiest-corridors map failed")
        map_slot.markdown(
            f"<div class='map-skeleton' role='alert' style='height:{map_height}px'>"
            "<b>The map couldn't be drawn.</b>"
            "<span>The stats and charts above still show the data. Try again.</span></div>",
            unsafe_allow_html=True,
        )
        if st.button("Retry map", key="corridor_map_retry", icon=":material/refresh:"):
            st.rerun()
    if len(drawn) < len(segments):
        capped = len(segments) - len(drawn) - missing_geometry
        notes = []
        if capped > 0 and not drawn.empty:
            notes.append(
                f"The map shows the {len(drawn):,} busiest drawn corridors "
                f"(at least {drawn['per_hour'].min():g} vehicles an hour); "
                "zoom in, or pick a city to see more streets."
            )
        if missing_geometry:
            notes.append(
                f"Geometry missing for {missing_geometry:,} corridors (no GTFS "
                "street shape): not drawn as straight schematic lines."
            )
        if notes:
            st.caption(" ".join(notes))


def _busiest_stops_chart(stops: pd.DataFrame, with_city: bool) -> None:
    section("Busiest stops", "Scheduled vehicles per hour.")
    top = stops.head(10).copy()
    top["label"] = top["name"].astype(str).map(iso)
    if with_city:
        top["label"] = top["label"] + ", " + top["city"].astype(str).map(iso)
    else:
        dup = top["label"].duplicated(keep=False)
        top.loc[dup, "label"] += ", " + top.loc[dup, "city"].astype(str).map(iso)
    top["label"] = top["label"].map(
        lambda text: text if len(text) <= 34 else text[:33].rstrip() + "…"
    )
    hbar_chart(
        top,
        label="label",
        value="per_hour",
        value_title="Vehicles per hour",
        label_limit=250,
        tick_count=4,
        tooltip=[
            alt.Tooltip("name:N", title="Stop"),
            alt.Tooltip("city:N", title="City"),
            alt.Tooltip("per_hour:Q", title="Vehicles per hour", format=",.1f"),
            alt.Tooltip("trips:Q", title="Trips in the window", format=","),
        ],
    )


def _segments_table(segments: pd.DataFrame, with_city: bool) -> None:
    section("Busiest corridors", "Between neighbouring stops, both directions combined.")
    cols = ["from_name", "to_name", *(["city"] if with_city else []), "per_hour"]
    shown = segments.head(25).assign(
        from_name=lambda d: [bilingual_text(a) for a in d["from_name"]],
        to_name=lambda d: [bilingual_text(a) for a in d["to_name"]],
    )
    st.dataframe(
        shown[cols],
        hide_index=True,
        width="stretch",
        height=380,
        column_config={
            "from_name": st.column_config.TextColumn("Between", width="large"),
            "to_name": st.column_config.TextColumn("And", width="large"),
            "city": st.column_config.TextColumn("City", width="small"),
            "per_hour": st.column_config.NumberColumn(
                "Vehicles/hour", format="localized", width="small"
            ),
        },
    )


def _corridor_map(
    place_name: str, segments: pd.DataFrame, stops: pd.DataFrame, hours: tuple[int, int]
) -> None:
    place = PLACES[place_name]
    seg = segments.copy()
    window = f"{hours[0]:02d}:00-{hours[1]:02d}:00"
    if not seg.empty:
        peak = max(seg["per_hour"].max(), 1)
        thin, thick = (0.8, 4.2) if place.is_country else (1.5, 8.5)
        seg["color"] = volume_colors(seg["per_hour"])
        seg["width"] = (thin + thick * (seg["per_hour"] / peak) ** 0.5).round(1)
        seg["title_html"] = [
            f"{bilingual_text(a, h1)} – {bilingual_text(b, h2)}"
            for a, b, h1, h2 in zip(
                seg["from_name"],
                seg["to_name"],
                seg.get("from_he", seg["from_name"]),
                seg.get("to_he", seg["to_name"]),
                strict=False,
            )
        ]
        per_day = seg["per_day"] if "per_day" in seg else pd.Series(0, index=seg.index)
        lines = seg["lines"] if "lines" in seg else pd.Series("", index=seg.index)
        city = seg["city"] if "city" in seg else pd.Series("", index=seg.index)
        seg["place"] = [bilingual_text(c) for c in city]
        seg["detail"] = [
            f"{ph:,.0f} vehicles/hour · {t:,} trips {window}"
            + (f" · {d:,} a day" if d else "")
            + " · geometry: gtfs_shape (GTFS street shape)"
            for ph, t, d in zip(seg["per_hour"], seg["trips"], per_day, strict=False)
        ]
        seg["lines_html"] = [f"Lines: {x}" if x else "" for x in lines]
        seg = seg.sort_values("per_hour")  # busiest drawn on top
    shown = stops.head(COUNTRY_MAP_STOPS) if place.is_country else stops
    codes = shown["code"] if "code" in shown else pd.Series("", index=shown.index)
    lines_col = shown["lines"] if "lines" in shown else pd.Series("", index=shown.index)
    he = shown["name_he"] if "name_he" in shown else shown["name"]
    st_rows = pd.DataFrame(
        {
            "lon": shown["lon"],
            "lat": shown["lat"],
            "title_html": [bilingual_text(n, h) for n, h in zip(shown["name"], he, strict=False)],
            "place": [
                bilingual_text(c) + (f" · stop {cd}" if cd else "")
                for c, cd in zip(shown["city"], codes, strict=False)
            ],
            "detail": [
                f"{ph:,.0f} vehicles/hour · {t:,} trips {window}"
                for ph, t in zip(shown["per_hour"], shown["trips"], strict=False)
            ],
            "lines_html": [f"Lines: {x}" if x else "" for x in lines_col],
        }
    )

    layers = [
        pdk.Layer(
            "PathLayer",
            id="segments",
            data=seg[
                ["path", "color", "width", "title_html", "place", "detail", "lines_html"]
            ].to_dict("records")
            if not seg.empty
            else [],
            get_path="path",
            get_color="color",
            get_width="width",
            width_units='"pixels"',
            cap_rounded=True,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 80],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=st_rows.to_dict("records"),
            get_position="[lon, lat]",
            get_fill_color=hex_to_rgb("#9c9c9c", 200),
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=12,
            radius_min_pixels=1.5 if not place.is_country else 2.5,
            radius_max_pixels=4,
            line_width_min_pixels=1,
            pickable=True,
        ),
    ]
    if place.is_country:
        lat, lon, zoom, height = 31.75, 34.95, 7.0, 680
    else:
        lat, lon, zoom, height = place.lat, place.lon, 13.2, 580
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=height,
        tooltip=tooltip_html(
            [("", "{place}"), ("", "{detail}"), ("", "{lines_html}")], title="{title_html}"
        ),
    )
