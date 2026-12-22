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

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st
import traffic_speed
from api_client import StrideAPIError
from config import (
    COUNTRY_LOOKBACK_MIN,
    DEFAULT_LOOKBACK_MIN,
    DEFAULT_PLACE,
    HIGHLIGHT,
    INK,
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
    page_intro,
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
LINE_KEY = "follow"

_OPERATOR_RGB = {name: hex_to_rgb(color, 235) for name, color in OPERATOR_COLORS.items()}
_OTHER_OPERATOR_RGB = hex_to_rgb(OTHER_OPERATOR_COLOR, 235)
_HIGHLIGHT_RGB = hex_to_rgb(HIGHLIGHT, 245)
_MUTED_RGB = hex_to_rgb(MUTED, 170)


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


def render() -> None:
    page_intro(
        "Every bus, live",
        "Where Israel's buses are right now and how fast they're moving. "
        "Click any bus to follow its line.",
    )

    c_area, c_window, c_auto, c_loc = st.columns([2, 1.7, 1.1, 1.8], vertical_alignment="bottom")
    with c_loc:
        here = location_control("geo_live", on_first_fix=_switch_to_near_me)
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
                "Tap **Use my location** to see the buses around you and the next buses at "
                "the stops near you. Your location is only used to look up what's around you "
                "while this page is open; it isn't saved.",
                icon=":material/near_me:",
            )
            return
        lat, lon = rounded(here)
        place = Place(NEAR_ME, lat, lon, zoom=NEAR_ME_ZOOM, radius_km=NEAR_ME_RADIUS_KM)
    else:
        place = PLACES[place_name]
    if place.is_country:
        c_window.segmented_control(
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
            c_window.segmented_control(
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
    auto = c_auto.toggle(
        "Auto-refresh",
        value=True,
        key="auto",
        help=f"Updates every {LIVE_REFRESH_EVERY.rstrip('s')} seconds.",
    )
    c_auto.toggle(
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
    try:
        if near_me:
            pings, fetched_at, truncated = fetch_live_pings_near(place.lat, place.lon, lookback)
        else:
            pings, fetched_at, truncated = fetch_live_pings(place.name, lookback)
    except StrideAPIError as e:
        report_api_error(e, where="live bus positions")
        return
    if truncated:
        st.warning(
            "The live feed hit its row cap, so the oldest reports in this window are missing. "
            "The count below is short. Shorten the look-back for a complete picture.",
            icon="⚠️",
        )

    buses = latest_per_vehicle(pings)
    if buses.empty:
        st.info(
            "No buses have reported in this area in the last few minutes. "
            "Late at night and on Shabbat most lines don't run.",
            icon="🌙",
        )
        # Still show where "here" is: the base map and, if shared, your position.
        map_deck(
            you_are_here_layers(here),
            lat=place.lat,
            lon=place.lon,
            zoom=place.zoom,
            key=MAP_KEY,
            on_select="rerun",
        )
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
    hero(
        f"{len(buses):,}",
        f"{'bus' if len(buses) == 1 else 'buses'} on the road {where}",
        f"Seen in the last {lookback} minutes · updated {fetched_at:%H:%M} Israel time · "
        f"newest report {humanize_age(newest_age)}",
    )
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

    # ---- Follow a line ------------------------------------------------------
    per_line = _per_line(buses)
    _apply_map_click(set(per_line["line_key"]))
    labels = _line_labels(per_line)
    st.markdown("**Find a line to follow**")
    shown, filtered = line_filters(per_line, "lf")
    options = [ALL_LINES, *shown["line_key"].tolist()]
    current = st.session_state.get(LINE_KEY, ALL_LINES)
    if current not in options and current in labels:
        options.append(current)  # a bus you clicked stays followed even if the filters skip it
    if current not in options:
        st.session_state[LINE_KEY] = ALL_LINES
    if filtered:
        st.caption(
            f"{len(shown):,} of {len(per_line):,} lines on the road match these filters. "
            + LIVE_NOTE
        )

    c_pick, c_link = st.columns([2.2, 3.2], vertical_alignment="bottom")
    followed = c_pick.selectbox(
        "Follow a line",
        options,
        format_func=lambda k: labels[k],
        key=LINE_KEY,
        help="Highlights that line's buses and draws its route. You can also click a bus on the map.",
    )
    highlight = followed != ALL_LINES
    if highlight:
        sample = buses.loc[buses["line_key"] == followed].iloc[0]
        link = f"/lines?line={sample['line']}" if sample["line"] not in ("", "?") else "/lines"
        c_link.markdown(f"[Timetable and every stop for {sample['line_name'].lower()} →]({link})")
        c_pick.button(
            "Show all lines", on_click=_clear_follow, type="tertiary", icon=":material/close:"
        )

    # ---- Map ----------------------------------------------------------------
    you = [("You", INK, "ring")] if here else []
    if highlight:
        line = buses.loc[buses["line_key"] == followed, "line_name"].iloc[0]
        legend(
            "",
            [
                (line, HIGHLIGHT, "dot"),
                ("Route", HIGHLIGHT, "line"),
                ("Other buses", MUTED, "dot"),
                *you,
            ],
        )
    else:
        legend(
            "Company",
            [(family, color, "dot") for family, _, color in OPERATOR_FAMILIES]
            + [("Other companies", OTHER_OPERATOR_COLOR, "dot")]
            + you,
        )
        # Route lines are drawn only in an area view, and only once the street shapes are built.
        routes_drawn = not place.is_country and street_shapes() is not None
        st.caption(
            "Bigger dots are faster: "
            + " · ".join(speed_band_labels())
            + "."
            + (" Thin lines are the routes along the streets." if routes_drawn else "")
        )

    layers = _map_layers(
        pings, buses, followed if highlight else None, place.is_country, lookback, now_utc
    )
    if st.session_state.get("traffic_speed"):
        grid = traffic_speed.speed_grid(buses)
        if grid.empty:
            st.caption("Traffic speed needs at least 3 moving buses in a 300 m cell — not enough here yet.")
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
    map_deck(
        layers,
        lat=place.lat,
        lon=place.lon,
        zoom=place.zoom,
        tooltip=tooltip_html(
            [("", "{to_html}"), ("", "{info}")],
            title="{title_html}",
        ),
        key=MAP_KEY,
        on_select="rerun",
    )

    if near_me:
        _nearby_board(place, here, pings)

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
    """Every line on the road, drawn along its streets in its company's colour.

    The followed line is left out (its route is drawn by _route_layers). When a line is
    followed, the others are dimmed so that line stands out."""
    lines = buses.dropna(subset=["line_ref"]).drop_duplicates("line_ref")
    paths = []
    for ref, op, key in zip(lines["line_ref"], lines["operator"], lines["line_key"], strict=False):
        if followed and key == followed:
            continue
        path = shapes.path(int(ref))
        if not path:
            continue
        if followed:
            color = hex_to_rgb(MUTED, 90)
        else:
            color = [*_OPERATOR_RGB.get(op, _OTHER_OPERATOR_RGB)[:3], 120]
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
            width_min_pixels=1.5,
            width_max_pixels=3,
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
        colors = [_OPERATOR_RGB.get(op, _OTHER_OPERATOR_RGB) for op in buses["operator"]]

    radii = [SPEED_RADIUS_M[b] for b in buses["band"]]
    cols = ["lon", "lat", "line", "title_html", "to_html", "info", "vehicle", "line_key"]
    records = buses[cols].assign(color=colors, radius=radii).to_dict("records")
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
        trail_rgb = hex_to_rgb(HIGHLIGHT, 200) if followed else hex_to_rgb(INK, 140)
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
            radius_min_pixels=2.2 if is_country else 3.5,
            radius_max_pixels=8,
            stroked=True,
            get_line_color=hex_to_rgb(SURFACE),
            line_width_min_pixels=1 if is_country else 2,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 90],
        )
    )

    if followed:
        # The route goes over the other (grey) buses so it reads as one line,
        # and the followed line's buses go on top again.
        layers += _route_layers(buses.loc[is_hl, ["gtfs_route_id", "line_ref"]])
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="buses_followed",
                data=[r for r in records if r["line_key"] == followed],
                get_position="[lon, lat]",
                get_fill_color="color",
                get_radius="radius",
                radius_min_pixels=3.5,
                radius_max_pixels=8,
                stroked=True,
                get_line_color=hex_to_rgb(SURFACE),
                line_width_min_pixels=2,
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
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
            )
        )
    return layers


def _route_layers(routes: pd.DataFrame) -> list[pdk.Layer]:
    """The followed line's route (both directions) along the streets, and its stops."""
    pairs = routes.dropna(subset=["gtfs_route_id"]).drop_duplicates("gtfs_route_id").head(4)
    shapes = street_shapes()
    paths, stops = [], []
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
            stops += [
                {
                    "coordinates": s["coordinates"],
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
            get_fill_color=hex_to_rgb(SURFACE),
            get_line_color=hex_to_rgb(HIGHLIGHT),
            stroked=True,
            get_radius=25,
            radius_min_pixels=2.5,
            radius_max_pixels=5,
            line_width_min_pixels=1.5,
            pickable=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Next buses at the stops near you
# ---------------------------------------------------------------------------


def _nearby_board(place: Place, here: dict | None, pings: pd.DataFrame) -> None:
    section(
        "Next buses near you",
        f"Every line stopping within {NEARBY_STOPS_RADIUS_M} m of you in the next "
        f"{NEARBY_WINDOW_MIN} minutes, at its closest stop. Due times are from the timetable; "
        "“Live” shows how far the bus still is from the stop when we can see it.",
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
