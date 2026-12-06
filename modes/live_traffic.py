"""
Live map: every bus in the chosen area, coloured by speed, with a short trail
behind it. Click a bus (or pick a line) to follow that line.

The data section is a fragment, so auto-refresh re-runs only the map and the
numbers, not the whole page. The map's starting view never changes between
refreshes, so a visitor's pan and zoom survive each update.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from api_client import StrideAPIError
from config import (
    COUNTRY_LOOKBACK_MIN,
    DEFAULT_LOOKBACK_MIN,
    DEFAULT_PLACE,
    HIGHLIGHT,
    INK,
    LIVE_REFRESH_EVERY,
    LOOKBACK_CHOICES_MIN,
    MUTED,
    PLACES,
    SPEED_BANDS,
    SURFACE,
    SERIES_1,
    hex_to_rgb,
)
from data_processor import (
    build_trails,
    humanize_age,
    latest_per_vehicle,
    speed_band_index,
    speed_band_labels,
)
from ui_components import (
    FONT_STACK,
    fetch_live_pings,
    fetch_route_shape,
    hbar_chart,
    hero,
    legend,
    map_deck,
    page_intro,
    report_api_error,
    section,
    stat_tiles,
    tooltip_html,
)

ALL_LINES = "__all__"
MAP_KEY = "live_map"
LINE_KEY = "follow"

_BAND_RGB = [hex_to_rgb(b.color, 235) for b in SPEED_BANDS]
_HIGHLIGHT_RGB = hex_to_rgb(HIGHLIGHT, 245)
_MUTED_RGB = hex_to_rgb(MUTED, 170)


def render() -> None:
    page_intro(
        "Every bus, live",
        "Where Israel's buses are right now and how fast they're moving. "
        "Click any bus to follow its line.",
    )

    c_area, c_window, c_auto = st.columns([2.2, 2, 1.2], vertical_alignment="bottom")
    place_name = c_area.selectbox(
        "Area", list(PLACES), index=list(PLACES).index(DEFAULT_PLACE),
        key="area", bind="query-params",
    )
    place = PLACES[place_name]
    if place.is_country:
        c_window.segmented_control(
            "Show the last", [COUNTRY_LOOKBACK_MIN], default=COUNTRY_LOOKBACK_MIN,
            format_func=lambda m: f"{m} min", disabled=True, key="mins_country",
            help="The whole-country view always shows the last 5 minutes.",
        )
        lookback = COUNTRY_LOOKBACK_MIN
    else:
        lookback = c_window.segmented_control(
            "Show the last", LOOKBACK_CHOICES_MIN, default=DEFAULT_LOOKBACK_MIN,
            format_func=lambda m: f"{m} min", required=True, key="mins",
            help="Buses seen in this window. Longer windows draw longer trails.",
        ) or DEFAULT_LOOKBACK_MIN
    auto = c_auto.toggle("Auto-refresh", value=True, key="auto",
                         help=f"Updates every {LIVE_REFRESH_EVERY.rstrip('s')} seconds.")

    if auto:
        _live_auto(place_name, lookback)
    else:
        _live_manual(place_name, lookback)


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _live_auto(place_name: str, lookback: int) -> None:
    _live_body(place_name, lookback)


@st.fragment
def _live_manual(place_name: str, lookback: int) -> None:
    if st.button("Refresh now", icon=":material/refresh:"):
        fetch_live_pings.clear()
    _live_body(place_name, lookback)


# ---------------------------------------------------------------------------

def _live_body(place_name: str, lookback: int) -> None:
    place = PLACES[place_name]
    try:
        pings, fetched_at = fetch_live_pings(place_name, lookback)
    except StrideAPIError as e:
        report_api_error(e, where="live bus positions")
        return

    buses = latest_per_vehicle(pings)
    if buses.empty:
        st.info("No buses have reported in this area in the last few minutes. "
                "Late at night and on Shabbat most lines don't run.", icon="🌙")
        return

    now_utc = pd.Timestamp.now(tz="UTC")
    buses = _decorate(buses, now_utc)
    pings = pings.assign(line_key=_line_keys(pings))

    # ---- Headline ---------------------------------------------------------
    where = "across Israel" if place.is_country else f"around {place_name}"
    newest_age = (now_utc - buses["recorded_at_time"].max()).total_seconds()
    hero(
        f"{len(buses):,}",
        f"buses on the road {where}",
        f"Seen in the last {lookback} minutes · updated {fetched_at:%H:%M:%S} Israel time · "
        f"newest report {humanize_age(newest_age)}",
    )
    moving = buses["velocity"] >= SPEED_BANDS[0].upper_kmh
    typical = buses.loc[moving, "velocity"].median()
    stat_tiles([
        ("Lines running", f"{buses['line_key'].nunique():,}", "Distinct lines with at least one bus reporting."),
        ("Moving right now", f"{moving.mean():.0%}",
         f"Share of buses going faster than {SPEED_BANDS[0].upper_kmh:g} km/h; the rest are at stops, "
         "lights or terminals."),
        ("Typical speed", f"{typical:.0f} km/h" if pd.notna(typical) else "–",
         "Median speed of the buses that are moving."),
        ("Operators", f"{buses['operator'].nunique():,}", "Bus companies with buses in view."),
    ])

    # ---- Follow a line ------------------------------------------------------
    options, labels = _line_options(buses)
    _apply_map_click(options)
    if st.session_state.get(LINE_KEY, ALL_LINES) not in options:
        st.session_state[LINE_KEY] = ALL_LINES

    c_pick, c_link = st.columns([2.2, 3.2], vertical_alignment="bottom")
    followed = c_pick.selectbox(
        "Follow a line", options, format_func=lambda k: labels[k], key=LINE_KEY,
        help="Highlights that line's buses and draws its route. You can also click a bus on the map.",
    )
    highlight = followed != ALL_LINES
    if highlight:
        sample = buses.loc[buses["line_key"] == followed].iloc[0]
        c_link.markdown(
            f"[Timetable and every stop for line {sample['line']} →](/lines?line={sample['line']})"
        )
        c_pick.button("Show all lines", on_click=_clear_follow, type="tertiary",
                      icon=":material/close:")

    # ---- Map ----------------------------------------------------------------
    if highlight:
        line = buses.loc[buses["line_key"] == followed, "line"].iloc[0]
        legend("", [(f"Line {line}", HIGHLIGHT, "dot"), ("Route", HIGHLIGHT, "line"),
                    ("Other buses", MUTED, "dot")])
    else:
        legend("Speed", [(lbl, band.color, "dot") for lbl, band in zip(speed_band_labels(), SPEED_BANDS)])

    layers = _map_layers(pings, buses, followed if highlight else None, place.is_country,
                         lookback, now_utc)
    map_deck(
        layers, lat=place.lat, lon=place.lon, zoom=place.zoom,
        tooltip=tooltip_html(
            [("To", "<bdi>{to_label}</bdi>"), ("Speed", "{speed_txt}"),
             ("Reported", "{age}"), ("Bus", "{vehicle}")],
            title="Line {line} · {operator}",
        ),
        key=MAP_KEY, on_select="rerun",
    )

    # ---- Rankings -----------------------------------------------------------
    c_lines, c_ops = st.columns(2, gap="large")
    with c_lines:
        section("Busiest lines right now", "Buses currently on the road, per line.")
        top_lines = (
            buses.groupby("line_key")
            .agg(line=("line", "first"), operator=("operator", "first"), buses=("vehicle", "count"))
            .reset_index()
            .sort_values(["buses", "line"], ascending=[False, True])
            .head(10)
        )
        top_lines["label"] = "Line " + top_lines["line"] + " · " + top_lines["operator"]
        hbar_chart(top_lines, label="label", value="buses", value_title="Buses on the road",
                   tooltip=[alt.Tooltip("label:N", title="Line"), alt.Tooltip("buses:Q", title="Buses")])
    with c_ops:
        section("Buses by operator", "Who is running the buses in view.")
        ops = buses["operator"].value_counts()
        top = ops.head(7)
        other = ops.iloc[7:].sum()
        ops_df = pd.DataFrame({"operator": top.index, "buses": top.values})
        if other:
            ops_df.loc[len(ops_df)] = [f"Other ({len(ops) - 7} operators)", int(other)]
        hbar_chart(ops_df, label="operator", value="buses", value_title="Buses on the road", keep_order=True,
                   tooltip=[alt.Tooltip("operator:N", title="Operator"), alt.Tooltip("buses:Q", title="Buses")])

    with st.expander(f"All {len(buses):,} buses as a table"):
        table = buses.sort_values(["line_num", "line", "operator"])[
            ["line", "operator", "to_label", "velocity", "age", "vehicle"]
        ]
        st.dataframe(
            table, hide_index=True, width="stretch", height=380,
            column_config={
                "line": st.column_config.TextColumn("Line", width="small"),
                "operator": st.column_config.TextColumn("Operator"),
                "to_label": st.column_config.TextColumn("Heading to", width="large"),
                "velocity": st.column_config.ProgressColumn("Speed (km/h)", format="%d",
                                                            min_value=0, max_value=100),
                "age": st.column_config.TextColumn("Last report"),
                "vehicle": st.column_config.TextColumn("Bus number"),
            },
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _line_keys(df: pd.DataFrame) -> pd.Series:
    """Stable id for a line (both directions): its 'makat' number, else the line_ref."""
    mkt = df["route_mkt"].astype("string")
    fallback = "lr" + df["line_ref"].astype("string").fillna("?")
    return mkt.fillna(fallback)


def _decorate(buses: pd.DataFrame, now_utc: pd.Timestamp) -> pd.DataFrame:
    age_s = (now_utc - buses["recorded_at_time"]).dt.total_seconds()
    velocity = buses["velocity"].fillna(0).clip(lower=0)
    return buses.assign(
        velocity=velocity,
        line=buses["route_short_name"],
        line_num=pd.to_numeric(buses["route_short_name"].str.extract(r"(\d+)")[0], errors="coerce"),
        line_key=_line_keys(buses),
        speed_txt=velocity.round().astype(int).astype(str) + " km/h",
        age=[humanize_age(s) for s in age_s],
        band=speed_band_index(velocity),
    )


def _line_options(buses: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    per_line = (
        buses.groupby("line_key")
        .agg(line=("line", "first"), operator=("operator", "first"),
             to=("to_label", "first"), n=("vehicle", "count"), num=("line_num", "first"))
        .reset_index()
        .sort_values(["num", "line", "operator"])
    )
    labels = {ALL_LINES: "All lines"}
    for row in per_line.itertuples():
        plural = "bus" if row.n == 1 else "buses"
        labels[row.line_key] = f"Line {row.line} · {row.operator} ({row.n} {plural})"
    return [ALL_LINES, *per_line["line_key"].tolist()], labels


def _apply_map_click(options: list[str]) -> None:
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


def _map_layers(
    pings: pd.DataFrame,
    buses: pd.DataFrame,
    followed: str | None,
    is_country: bool,
    lookback: int,
    now_utc: pd.Timestamp,
) -> list[pdk.Layer | None]:
    if followed:
        is_hl = buses["line_key"] == followed
        colors = [(_HIGHLIGHT_RGB if h else _MUTED_RGB) for h in is_hl]
    else:
        is_hl = pd.Series(False, index=buses.index)
        colors = [_BAND_RGB[b] for b in buses["band"]]

    cols = ["lon", "lat", "line", "operator", "to_label", "speed_txt", "age", "vehicle", "line_key"]
    records = buses[cols].assign(color=colors).to_dict("records")
    # Draw the followed line last so its buses sit on top.
    records.sort(key=lambda r: r["line_key"] == followed)

    layers: list[pdk.Layer | None] = []

    if followed:
        layers += _route_layers(buses.loc[is_hl, "gtfs_route_id"])

    if not is_country:
        start = now_utc - pd.Timedelta(minutes=lookback)
        trail_pings = pings if not followed else pings[pings["line_key"] == followed]
        trails = build_trails(trail_pings, start)
        trail_rgb = hex_to_rgb(HIGHLIGHT, 200) if followed else hex_to_rgb(SERIES_1, 150)
        if trails:
            layers.append(pdk.Layer(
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
            ))

    layers.append(pdk.Layer(
        "ScatterplotLayer",
        id="buses",
        data=records,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius=90,
        radius_min_pixels=2.2 if is_country else 3.5,
        radius_max_pixels=8,
        stroked=True,
        get_line_color=hex_to_rgb(SURFACE),
        line_width_min_pixels=1 if is_country else 2,
        pickable=True,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 90],
    ))

    if followed:
        layers.append(pdk.Layer(
            "TextLayer",
            id="labels",
            data=[r for r in records if r["line_key"] == followed],
            get_position="[lon, lat]",
            get_text="line",
            get_size=12,
            get_color=hex_to_rgb(INK),
            get_pixel_offset=[0, -16],
            background=True,
            get_background_color=hex_to_rgb(SURFACE, 235),
            background_padding=[5, 2, 5, 2],
            font_family=f'"{FONT_STACK}"',
            font_weight=600,
            character_set='"auto"',
        ))
    return layers


def _route_layers(route_ids: pd.Series) -> list[pdk.Layer]:
    ids = [int(x) for x in route_ids.dropna().unique()[:4]]
    paths, stops = [], []
    for rid in ids:
        try:
            shape = fetch_route_shape(rid)
        except StrideAPIError:
            continue
        if shape is None or not shape.is_drawable:
            continue
        paths.append({"path": shape.path})
        stops += [{"coordinates": s["coordinates"], "name": s["name"]} for s in shape.stops]
    if not paths:
        return []
    return [
        pdk.Layer("PathLayer", id="route", data=paths, get_path="path",
                  get_color=hex_to_rgb(HIGHLIGHT, 150), width_min_pixels=3,
                  cap_rounded=True, joint_rounded=True),
        pdk.Layer("ScatterplotLayer", id="route_stops", data=stops, get_position="coordinates",
                  get_fill_color=hex_to_rgb(SURFACE), get_line_color=hex_to_rgb(HIGHLIGHT),
                  stroked=True, get_radius=25, radius_min_pixels=2.5, radius_max_pixels=5,
                  line_width_min_pixels=1.5),
    ]
