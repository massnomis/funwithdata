"""
Lines: look up a line number and see where it goes, every stop, today's
departures and where its vehicles are right now.

Many numbers are used by several different lines (line 1 runs in dozens of
cities). The chooser says what kind of line each one is and where it runs,
on a list and a map, nearest first once the visitor shares their location.

The line number is synced to the URL (?line=480), so any line has a link.
"""

from __future__ import annotations

import math

import altair as alt
import i18n
import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import (
    HIGHLIGHT,
    INK,
    INK_2,
    LIVE_REFRESH_EVERY,
    LIVE_STALE_NEWEST_MIN,
    LIVE_TRACKED_SERVICES,
    MUTED,
    OPERATOR_COLORS,
    OTHER_OPERATOR_COLOR,
    SERIES_1,
    SURFACE,
    hex_to_rgb,
)
from data_processor import (
    bilingual,
    bilingual_text,
    bus_tooltip_fields,
    distance_km,
    esc,
    format_distance,
    humanize_age,
    iso,
    latest_per_vehicle,
    line_directions,
    nearby_departures_board,
    refine_line_distances,
    summarize_line_groups,
    vehicle_filter_mask,
)
from ui_components import (
    LIVE_NOTE,
    column_chart,
    current_lang,
    english_names,
    example_lines,
    fetch_departures,
    fetch_line_pings_adaptive,
    fetch_nearby_arrivals,
    fetch_route_shape,
    fetch_route_shapes,
    fetch_trip_schedules,
    get_place_lookup,
    get_routes,
    israel_now,
    israel_today,
    legend,
    line_catalog,
    line_filters,
    lines_at_stops,
    location_control,
    map_deck,
    newest_stops_day,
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
    you_are_here_layers,
)

PICK_KEY = "line_pick"
KIND_KEY = "line_kind"
CHOOSER_MAP_KEY = "line_chooser_map"
OPEN_KEY = "open_line"  # a line opened from the results list that has no number (trains)
RESULTS_KEY = "line_results"
RESULTS_MAX = 400
CHOOSER_MAP_HEIGHT = 430
REFINE_NEAREST = 8  # lines whose distance from you is measured stop by stop


def render() -> None:
    page_intro(
        "Lines",
        "Every line's route, stops, departures and live vehicles.",
    )

    routes = get_routes()
    if routes.empty:
        st.warning("Today's schedule hasn't loaded yet. Try again in a minute.", icon="⏳")
        return
    catalog = line_catalog()

    with st.container(key="line_search"):
        with st.container(key="line_search_row"):
            c_q, c_loc = st.columns([2.1, 1], vertical_alignment="bottom")
            query = c_q.text_input(
                "Line number",
                key="line",
                value=st.query_params.get("line", ""),
                placeholder="e.g. 480",
                max_chars=8,
                on_change=_sync_line_query_param,
            ).strip()
            with c_loc:
                here = location_control("geo_lines", on_first_fix=_nearest_first)
        if query:
            st.session_state.pop(OPEN_KEY, None)

        # The filters narrow whatever the search finds (or the whole schedule without a search).
        in_search = (
            catalog[catalog["line"].str.casefold() == query.casefold()] if query else catalog
        )
        st.markdown("**Narrow the lines**")
        allowed, filtered = line_filters(in_search, "lf_lines")
        st.caption(LIVE_NOTE)

    opened = st.session_state.get(OPEN_KEY)
    if not query and opened:
        matches = routes[routes["route_mkt"].astype(str) == opened]
        st.button(
            "Back to the list",
            on_click=st.session_state.pop,
            args=(OPEN_KEY,),
            icon=":material/arrow_back:",
        )
    elif not query:
        if filtered:
            _results_list(allowed)
        else:
            examples = example_lines(5)
            if examples:
                st.markdown(
                    "**Pick a line above, or choose an example below** — its route, stops, "
                    "departures and live vehicles will appear here."
                )
                cols = st.columns(len(examples))
                for col, (num, hint) in zip(cols, examples, strict=False):
                    col.button(
                        f"Line {num}", help=hint, on_click=_set_line, args=(num,), width="stretch"
                    )
            else:
                st.markdown("Use the filters above to browse every line.")
        return
    else:
        matches = routes[routes["route_short_name"].str.casefold() == query.casefold()]
        if matches.empty:
            st.info(f"There's no line {query} in today's schedule.", icon="🔎")
            return
        matches = matches[matches["route_mkt"].astype(str).isin(set(allowed["key"]))]
        if matches.empty:
            st.info(
                f"Line {query} exists, but none of the lines numbered {query} match these filters. "
                "Clear a filter to see them.",
                icon="🔎",
            )
            return

    # Once a line is picked, hide the search/filter stack behind a sticky summary.
    change_open = bool(st.session_state.get("line_change_open", False))
    if not change_open:
        # The search box still runs (and keeps its state) but takes no vertical space.
        st.html("<style>.st-key-line_search{display:none;}</style>")

    groups = _line_groups(matches, here)
    with st.container(key="line_chooser_wrap"):
        chosen = _choose_line(groups, query or "", here)
    if not change_open and len(groups) > 1:
        st.html("<style>.st-key-line_chooser_wrap{display:none;}</style>")
    info = groups.loc[groups["key"] == chosen].iloc[0]
    group = matches[matches["route_mkt"].astype(str) == chosen]
    ordered = group.sort_values(["route_direction", "route_alternative", "id"]).reset_index(
        drop=True
    )
    if info["kind"] == "Train":
        # Trains: dozens of trips share each pair of end stations; one entry per pair.
        variants = ordered.drop_duplicates(["origin_stop", "dest_stop"]).reset_index(drop=True)
        variant = _pick_variant(variants)
        _line_summary(query, variant, change_open)
        _maybe_scroll_to_results()
        _render_line_live(variant, ordered, info, here)
        _scroll_if_pending()
        return

    # Everything else runs both ways: pick a direction, then (rarely) a shorter variant.
    directions = line_directions(ordered)
    _line_summary(query, _direction_preview(directions, chosen), change_open)
    _maybe_scroll_to_results()
    shown, variant = _pick_direction(directions, chosen)
    _render_line_live(variant, ordered, info, here, directions, shown)
    _scroll_if_pending()


def _sync_line_query_param() -> None:
    """Keep query params in sync with the line widget without bind="query-params"
    (which blocks st.switch_page)."""
    val = st.session_state.get("line", "").strip()
    if val:
        st.query_params["line"] = val
        st.session_state["line_change_open"] = False
    else:
        st.query_params.pop("line", None)


def _set_line(num: str) -> None:
    st.session_state["line"] = num
    st.session_state["line_change_open"] = False
    st.session_state["line_scroll"] = True
    st.query_params["line"] = num


def _maybe_scroll_to_results() -> None:
    """Mark where a selected line's route and map start."""
    scroll_marker("line_results")
    if st.session_state.pop("line_scroll", False):
        st.session_state["_line_scroll_now"] = True


def _scroll_if_pending() -> None:
    """After a line is picked, bring its route and map to the top of the screen."""
    if st.session_state.pop("_line_scroll_now", False):
        scroll_to_anchor("line_results")


def _open_line_change() -> None:
    st.session_state["line_change_open"] = True


def _close_line_change() -> None:
    st.session_state["line_change_open"] = False


def _line_summary(query: str, variant: pd.Series, change_open: bool) -> None:
    """The sticky 'Line 480 · To Jerusalem — Change' bar shown once a line is picked."""
    to = iso(variant.get("to_label") or "")
    label = f"Line {query} · To {to}" if query else f"{variant.get('line_name', '')} · To {to}"
    with st.container(key="line_summary"):
        c_text, c_button = st.columns([5.5, 1], vertical_alignment="center")
        c_text.markdown(f"**{esc(label)}**")
        if change_open:
            c_button.button(
                "Done",
                key="line_change_done",
                icon=":material/check:",
                on_click=_close_line_change,
                width="stretch",
            )
        else:
            c_button.button(
                "Change",
                key="line_change",
                icon=":material/edit:",
                on_click=_open_line_change,
                width="stretch",
            )


def _direction_preview(directions: list[dict], key: str) -> pd.Series:
    """The variant the single direction selector currently points at (for the summary)."""
    choices = [(di, ri) for di, d in enumerate(directions) for ri in range(len(d["rows"]))]
    try:
        idx = int(st.session_state.get(f"way_{key}", 0) or 0)
    except (TypeError, ValueError):
        idx = 0
    idx = min(max(idx, 0), len(choices) - 1)
    di, ri = choices[idx]
    return directions[di]["rows"].iloc[ri]


def _results_list(lines: pd.DataFrame) -> None:
    """Every line that matches the filters, as a list to open one from."""
    if lines.empty:
        st.info("No lines match these filters.", icon="🔎")
        return
    lines = lines.assign(
        _num=pd.to_numeric(lines["line"].str.extract(r"(\d+)")[0], errors="coerce")
    ).sort_values(["operator", "service", "_num", "line", "area"], na_position="last")
    section(
        f"{len(lines):,} lines match",
        "Pick a row to open that line: its route, every stop, departures and live positions.",
    )
    shown = lines.head(RESULTS_MAX)
    st.session_state["_result_rows"] = shown[["key", "line"]].to_dict("records")
    table = pd.DataFrame(
        {
            "Line": [
                "–"
                if pd.isna(v) or str(v).strip().lower() in ("", "nan", "line nan")
                else str(v).removeprefix("Line ")
                for v in shown["line_name"]
            ],
            "Operator": shown["operator"].map(iso).to_numpy(),
            "Type": shown["service"].to_numpy(),
            "Kind": [
                f"{k} · night" if n else k
                for k, n in zip(shown["kind"], shown["night"], strict=False)
            ],
            "Runs": shown["area"].map(iso).to_numpy(),
            "Live": [
                "Live" if sv in LIVE_TRACKED_SERVICES else "Timetable only"
                for sv in shown["service"]
            ],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(440, 36 * len(table) + 40),
        key=RESULTS_KEY,
        on_select=_open_result,
        selection_mode="single-row",
        column_config={
            "Line": st.column_config.TextColumn("Line", width="small"),
            "Operator": st.column_config.TextColumn("Operator", width="medium"),
            "Type": st.column_config.TextColumn("Type", width="small"),
            "Kind": st.column_config.TextColumn("Kind", width="medium"),
            "Runs": st.column_config.TextColumn("Runs", width="large"),
            "Live": st.column_config.TextColumn("Positions", width="small"),
        },
    )
    if len(lines) > RESULTS_MAX:
        st.caption(f"Showing the first {RESULTS_MAX:,}. Narrow the filters or search a number.")


def _open_result() -> None:
    """A row picked in the results list opens that line."""
    try:
        rows = st.session_state[RESULTS_KEY].selection.rows
    except (KeyError, AttributeError):
        return
    if not rows:
        return
    item = st.session_state.get("_result_rows", [])[rows[0]]
    st.session_state.pop(PICK_KEY, None)
    st.session_state.pop(KIND_KEY, None)
    if item["line"]:
        st.session_state["line"] = item["line"]
        st.session_state[PICK_KEY] = item["key"]
        st.session_state["line_scroll"] = True
    else:
        st.session_state[OPEN_KEY] = item["key"]


def _nearest_first() -> None:
    """When a location first arrives, let the chooser jump to the nearest line."""
    st.session_state.pop(PICK_KEY, None)


# ---------------------------------------------------------------------------
# Choosing which line / direction
# ---------------------------------------------------------------------------


def _line_groups(matches: pd.DataFrame, here: dict | None) -> pd.DataFrame:
    try:
        by_stop, by_city = get_place_lookup(newest_stops_day())
    except StrideAPIError:
        by_stop, by_city = {}, {}
    point = (float(here["lat"]), float(here["lon"])) if here else None
    shapes = street_shapes()
    groups = summarize_line_groups(matches, by_stop, by_city, point, shapes)
    if point is not None and len(groups) > 1 and not groups["away_exact"].all():
        # Lines without a street shape were estimated from their two ends;
        # measure the closest few of those to their nearest stop instead.
        todo = groups[~groups["away_exact"]].head(REFINE_NEAREST)
        ids = tuple(int(r) for r in todo["route_id"])
        groups = refine_line_distances(groups, fetch_route_shapes(ids), point)
    return groups


def _choice_label(row: pd.Series) -> str:
    label = f"{row['kind']} · {iso(row['area'])} · {iso(row['operator'])}"
    if pd.notna(row["away_km"]):
        label += " · " + _away_text(row)
    return label


def _away_text(row: pd.Series) -> str:
    """'350 m from you' when measured to the route, 'about 4 km from you' when estimated."""
    if row["away_exact"]:
        return f"{format_distance(row['away_km'])} from you"
    return f"about {format_distance(row['away_km'])} from you"


def _choose_line(groups: pd.DataFrame, query: str, here: dict | None) -> str:
    """List + map of every line that uses this number. Returns the chosen key."""
    if len(groups) == 1:
        return groups["key"].iloc[0]

    title = f"{len(groups)} different lines are numbered {query}"
    hint = "Nearest to you first. " if here else "Share your location to sort them by distance. "
    section(
        title,
        hint + "These are separate lines, not the two directions of one line. Pick one from the "
        "list, or tap it on the map, then choose a direction.",
    )

    shown = groups
    keys = shown["key"].tolist()

    c_list, c_map = st.columns([1, 1.45], gap="medium")
    with c_list:
        _apply_chooser_click(set(keys))
        if st.session_state.get(PICK_KEY) not in keys:
            st.session_state[PICK_KEY] = keys[0]
        labels = dict(zip(groups["key"], groups.apply(_choice_label, axis=1), strict=False))
        chosen = st.selectbox(f"Which line {query}?", keys, format_func=labels.get, key=PICK_KEY)

        row = groups.loc[groups["key"] == chosen].iloc[0]
        both = row.get("directions", 1) >= 2
        facts = [
            f"**{esc(row['kind'])}** run by **{esc(row['operator'])}**",
            f"<span style='color:{INK_2}'>Runs {'both ways ' if both else ''}between</span>"
            f" {bilingual(row['end_a'])}",
            f"<span style='color:{INK_2}'>and</span> {bilingual(row['end_b'])}",
        ]
        extra = []
        if pd.notna(row["length_km"]) and row["length_km"] >= 1:
            extra.append(f"{format_distance(row['length_km'])} end to end as the crow flies")
        if pd.notna(row["away_km"]):
            extra.append(("passes " if row["away_exact"] else "") + _away_text(row))
        if extra:
            facts.append(f"<span style='color:{INK_2}'>{' · '.join(extra).capitalize()}</span>")
        st.markdown("<br>".join(facts), unsafe_allow_html=True)

    with c_map:
        # One swatch per company on the map, in the colour its lines are drawn in. The pick
        # keeps its company colour and gets a white outline, named first in the legend.
        ops = list(dict.fromkeys(shown["operator"].dropna().astype(str)))
        company_items = [
            (iso(op), OPERATOR_COLORS.get(op, OTHER_OPERATOR_COLOR), "line") for op in ops
        ]
        pick_item = [("Your pick (white outline)", INK, "line")]
        legend("", pick_item + company_items + ([("You", INK, "ring")] if here else []))
        _chooser_map(shown, chosen, here)
    return chosen


def _apply_chooser_click(allowed: set[str]) -> None:
    """A click on a line in the chooser map picks it (applied before the selectbox exists)."""
    state = st.session_state.get(CHOOSER_MAP_KEY)
    try:
        objects = state["selection"]["objects"] or {}
    except (KeyError, TypeError):
        objects = {}
    clicked = (objects.get("candidates") or []) + (objects.get("candidate_ends") or [])
    if not clicked:
        st.session_state["_chooser_click"] = None
        return
    key = str(clicked[0].get("key"))
    if st.session_state.get("_chooser_click") == key:
        return  # the same, already-applied click is still selected
    st.session_state["_chooser_click"] = key
    if key in allowed:
        st.session_state[PICK_KEY] = key


def _chooser_map(groups: pd.DataFrame, chosen: str, here: dict | None) -> None:
    placed = groups.dropna(subset=["o_lat", "o_lon"]).copy()
    placed["d_lat"] = placed["d_lat"].fillna(placed["o_lat"])
    placed["d_lon"] = placed["d_lon"].fillna(placed["o_lon"])
    if placed.empty:
        st.caption("No map positions for these lines.")
        return
    placed["is_pick"] = placed["key"] == chosen
    placed = placed.sort_values("is_pick")  # the pick is drawn last, on top
    away = placed.apply(lambda r: _away_text(r) if pd.notna(r["away_km"]) else "", axis=1)
    records = pd.DataFrame(
        {
            "key": placed["key"],
            # GTFS street shape only (summarize_line_groups fills path from
            # gtfs_feed StreetShapes). Geometry missing keeps path=None:
            # no straight end-to-end line drawn as if it were the street.
            "path": [
                p if isinstance(p, list) and len(p) >= 2 else None
                for p in placed["path"]
            ],
            "geometry": [
                "gtfs_shape" if isinstance(p, list) and len(p) >= 2 else "missing"
                for p in placed["path"]
            ],
            "title": [
                f"{k} · {bilingual_text(o)}"
                for k, o in zip(placed["kind"], placed["operator"], strict=False)
            ],
            "area": [bilingual_text(a) for a in placed["area"]],
            "ends": [
                f"{bilingual_text(a)} to {bilingual_text(b)}"
                for a, b in zip(placed["end_a"], placed["end_b"], strict=False)
            ],
            "away": [
                " · ".join(
                    t
                    for t in (
                        f"{n:,} route variant{'s' if n != 1 else ''}",
                        a,
                    )
                    if t
                )
                for n, a in zip(placed["variants"], away, strict=False)
            ],
            # Each route in its company's colour; the pick is fully opaque and drawn thicker.
            "color": [
                hex_to_rgb(OPERATOR_COLORS.get(o, OTHER_OPERATOR_COLOR), 255 if p else 200)
                for o, p in zip(placed["operator"], placed["is_pick"], strict=False)
            ],
            "width": [6 if p else 3 for p in placed["is_pick"]],
        }
    )
    ends = (
        pd.concat(
            [
                records.assign(
                    position=[[float(a), float(b)] for a, b in zip(
                        placed["o_lon"], placed["o_lat"], strict=False)]
                ),
                records.assign(
                    position=[[float(a), float(b)] for a, b in zip(
                        placed["d_lon"], placed["d_lat"], strict=False)]
                ),
            ]
        )
        .drop(columns="path")
        .to_dict("records")
    )

    every = [pt for p in records["path"] if p for pt in p] + [
        [float(a), float(b)]
        for a, b in zip(placed["o_lon"], placed["o_lat"], strict=False)
    ]
    lons = [pt[0] for pt in every]
    lats = [pt[1] for pt in every]
    if here:
        lats.append(float(here["lat"]))
        lons.append(float(here["lon"]))
    lat, lon, zoom = _fit_view(
        [[x, y] for x, y in zip(lons, lats, strict=False)], width=700, height=CHOOSER_MAP_HEIGHT
    )

    # A white outline under the pick, so it stands out without losing its company colour.
    pick_paths = [
        {"path": p}
        for p in records.loc[placed["is_pick"].to_numpy(), "path"] if p
    ]
    drawn_records = records[records["path"].notna()]
    layers = [
        pdk.Layer(
            "PathLayer",
            id="pick_outline",
            data=pick_paths,
            get_path="path",
            get_color=hex_to_rgb(INK, 235),
            get_width=11,
            width_units='"pixels"',
            cap_rounded=True,
        ),
        pdk.Layer(
            "PathLayer",
            id="candidates",
            data=drawn_records.to_dict("records"),
            get_path="path",
            get_color="color",
            get_width="width",
            width_units='"pixels"',
            cap_rounded=True,
            pickable=True,
            auto_highlight=True,
            highlight_color=[255, 255, 255, 255],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="candidate_ends",
            data=ends,
            get_position="position",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=1,
            radius_min_pixels=5,
            radius_max_pixels=5,
            line_width_min_pixels=2,
            pickable=True,
        ),
        *you_are_here_layers(here),
    ]
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=CHOOSER_MAP_HEIGHT,
        key=CHOOSER_MAP_KEY,
        on_select="rerun",
        tooltip=tooltip_html([("", "{area}"), ("", "{ends}"), ("", "{away}")], title="{title}"),
    )
    missing = int((records["geometry"] != "gtfs_shape").sum())
    if missing:
        st.caption(
            f"Geometry missing for {missing} of {len(records)} lines here: only "
            "their end stops are marked — no straight schematic line is drawn "
            "as the street. Solid lines follow GTFS street shapes."
        )
    else:
        st.caption("Lines follow GTFS street shapes (geometry: gtfs_shape).")


def _pick_variant(variants: pd.DataFrame) -> pd.Series:
    if len(variants) == 1:
        return variants.iloc[0]
    dup_to = variants["to_label"].duplicated(keep=False)
    labels = []
    for row, dup in zip(variants.itertuples(), dup_to, strict=False):
        label = f"To {iso(row.to_label)}"
        if dup:
            label += f", from {iso(row.origin_stop)}"
        if label in labels:  # still ambiguous: number it
            label += f" ({labels.count(label) + 1})"
        labels.append(label)
    key = f"dir_{variants['route_mkt'].iloc[0]}"
    if len(variants) <= 3:
        idx = st.radio(
            "Direction",
            range(len(variants)),
            format_func=lambda i: labels[i],
            horizontal=True,
            key=key,
        )
    else:
        idx = st.selectbox(
            f"Route variant ({len(variants)})",
            range(len(variants)),
            format_func=lambda i: labels[i],
            key=key,
        )
    return variants.iloc[idx]


def _pick_direction(directions: list[dict], key: str) -> tuple[int, pd.Series]:
    """One selector for both direction and route variant (no duplicate 'Both ways' cards)."""
    choices: list[tuple[int, int]] = [
        (di, ri) for di, d in enumerate(directions) for ri in range(len(d["rows"]))
    ]
    if len(choices) == 1:
        di, ri = choices[0]
        return di, directions[di]["rows"].iloc[ri]

    def label(choice: tuple[int, int]) -> str:
        di, ri = choice
        d = directions[di]
        text = iso(d["label"])
        if len(d["rows"]) > 1:
            text += f" · {iso(d['rows']['variant_label'].iloc[ri])}"
        return text

    # Keep the old session key so links/tests that picked a way still start on it.
    pick = st.selectbox(
        f"Direction ({len(choices)})",
        range(len(choices)),
        format_func=lambda i: label(choices[i]),
        key=f"way_{key}",
        help="Both directions, and any shorter or alternative route, are in this one list. "
        "The main route is the usual one.",
    )
    di, ri = choices[int(pick)]
    return di, directions[di]["rows"].iloc[ri]


# ---------------------------------------------------------------------------
# The line itself
# ---------------------------------------------------------------------------


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _render_line_live(
    v: pd.Series,
    variants: pd.DataFrame,
    info: pd.Series,
    here: dict | None,
    directions: list[dict] | None = None,
    shown: int = 0,
) -> None:
    """The line page's live section, refreshing like the Live map.

    Shape and departures come from long-lived caches, so each refresh costs
    only the shared-cache live fetch (CACHE_TTL_LIVE_SEC), however many
    visitors watch the same line.
    """
    _render_line(v, variants, info, here, directions, shown)


def _render_line(
    v: pd.Series,
    variants: pd.DataFrame,
    info: pd.Series,
    here: dict | None,
    directions: list[dict] | None = None,
    shown: int = 0,
) -> None:
    """One line: the chosen direction in full, and how the line runs each way.

    `directions` (from `line_directions`) is None for trains, whose two ways are
    listed as separate lines."""
    is_train = info["kind"] == "Train"
    try:
        shape = fetch_route_shape(int(v["id"]))
        first_stop = shape.stops[0].get("stop_id") if shape and shape.stops else None
        departures = fetch_departures(
            int(v["id"]), first_stop, str(v.get("date") or israel_today())[:10]
        )
        refs = tuple(int(x) for x in variants["line_ref"].dropna().unique())[:40]
        line_pings, lookback, newest_age_s = fetch_line_pings_adaptive(refs, 10)
    except StrideAPIError as e:
        report_api_error(e, where=str(v["line_name"]).lower())
        return
    live_all = latest_per_vehicle(line_pings)
    lang = current_lang()
    with st.expander(i18n.t("vehicle_details", lang), expanded=False):
        prefs = vehicle_toggles(st, lang)
    live = live_all[
        vehicle_filter_mask(
            live_all,
            accessible_only=prefs["accessible_only"],
            electric_only=prefs["electric_only"],
        )
    ]
    if not live_all.empty and live.empty and (prefs["accessible_only"] or prefs["electric_only"]):
        st.info(i18n.t("vehicle_filter_empty", lang), icon=":material/filter_alt_off:")

    name = str(v.get("line_name") or "").strip()
    if not name or name.lower() in ("nan", "line nan", info["kind"].lower()):
        ends = [
            str(c)
            for c in (v.get("origin_city"), v.get("dest_city"))
            if c and str(c).lower() != "nan"
        ]
        title = " ↔ ".join(ends) if ends else info["kind"]
    else:
        title = name
    kind_part = "" if title == info["kind"] else f" · {esc(info['kind'])}"

    def place(stop: str, city: str, stop_he: str) -> str:
        return bilingual(stop) + (f", {bilingual(city)}" if city else "")

    st.markdown(
        f"<div style='font-size:1.6rem;font-weight:650;margin-top:.6rem'>{esc(title)}"
        f" <span style='color:{INK_2};font-weight:400'>· {bilingual(v['operator'])}{kind_part}</span></div>"
        f"<div style='color:{INK_2};margin-bottom:.8rem'>From {place(v['origin_stop'], v['origin_city'], v.get('origin_stop_he'))}"
        f" to {place(v['dest_stop'], v['dest_city'], v.get('dest_stop_he'))}</div>",
        unsafe_allow_html=True,
    )
    checked = israel_now()
    caption = (
        f"Live positions checked {checked:%H:%M:%S}, updating automatically every "
        f"{LIVE_REFRESH_EVERY.rstrip('s')} seconds · last {lookback} min"
    )
    if lookback > 10:
        caption += " (widened automatically)"
    if newest_age_s is not None and newest_age_s > LIVE_STALE_NEWEST_MIN * 60:
        caption += (
            f" · newest report on this line is {humanize_age(newest_age_s)}, so "
            "these are the last known positions"
        )
    elif newest_age_s is not None:
        caption += f" · newest report on this line {humanize_age(newest_age_s)}"
    st.caption(caption)

    now = israel_now()
    noun = _vehicle(info["kind"])
    if is_train or not directions:
        own = set(refs) if is_train else {int(v["line_ref"])}
    else:
        own = directions[shown]["line_refs"]  # every variant going this way, shortened ones too
    this_way = live[live["line_ref"].isin(own)] if not live.empty else live
    other_way = live[~live["line_ref"].isin(own)] if not live.empty else live
    trip_min = shape.stops[-1]["minutes"] if shape and shape.stops else None
    upcoming = departures[departures > now] if not departures.empty else departures
    mine = _your_stop(shape, here)

    stat_rows: list[tuple[str, str, str | None]] | None = None
    mine_text: str | None = None
    if is_train or not directions:
        stat_rows = [
            (
                "Running now",
                f"{len(this_way):,}",
                f"{_plural(noun).capitalize()} on this direction that reported in the last "
                f"{lookback} minutes.",
            ),
            ("Stops", f"{len(shape.stops):,}" if shape else "No stop list", None),
            (
                "Trips today",
                f"{len(departures):,}",
                "Scheduled departures in today's timetable.",
            ),
            (
                "Trip time",
                f"{trip_min:,} min" if trip_min else "No trip time yet",
                "Scheduled, first stop to last.",
            ),
            (
                "Next departure",
                f"{upcoming.iloc[0]:%H:%M}" if not upcoming.empty else "None today",
                "From the first stop, per the timetable.",
            ),
        ]
        if mine is not None:
            mine_text = _your_stop_text(v, mine, line_pings, here, noun)
        other_paths: list[dict] = []
    else:
        selected = {
            "shape": shape,
            "departures": departures,
            "mine": mine,
            "variant": v,
        }
        other_paths = _both_ways(directions, shown, selected, live, line_pings, here, noun, now)

    # ---- Map ---------------------------------------------------------------
    route_op = str(v.get("operator") or "")
    to_here = iso(v["to_label"])
    items = [
        (
            f"Route to {to_here}" if other_paths else f"Route run by {iso(route_op)}",
            OPERATOR_COLORS.get(route_op, OTHER_OPERATOR_COLOR),
            "line",
        ),
    ]
    items += [(f"Route to {iso(o['to'])}", MUTED, "line") for o in other_paths if o["path"]]
    items.append((f"{noun.capitalize()} heading to {to_here}", HIGHLIGHT, "dot"))
    if not other_way.empty:
        other_to = (
            f"heading to {iso(other_paths[0]['to'])}"
            if len(other_paths) == 1
            else "going the other way"
        )
        items.append((f"{noun.capitalize()} {other_to}", MUTED, "dot"))
    if here:
        items.append(("You", INK, "ring"))
    legend("", items)
    if shape and shape.is_drawable:
        _line_map(
            shape,
            v["line_ref"],
            this_way,
            other_way,
            here,
            mine,
            departures,
            now,
            line_pings,
            str(v.get("operator") or ""),
            [o["path"] for o in other_paths if o["path"]],
            lookback_min=lookback,
            prefs=prefs,
            lang=lang,
        )
    else:
        st.info("No stop list for this variant today.")

    # ---- Timetable ---------------------------------------------------------
    c_dep, c_stops = st.columns([1.15, 1], gap="large")
    with c_dep:
        section("Departures by hour", "Scheduled trips leaving the first stop, today.")
        if departures.empty:
            st.caption("No trips scheduled today.")
        else:
            per_hour = departures.dt.hour.value_counts().reindex(range(24), fill_value=0)
            df = pd.DataFrame({"hour": [f"{h:02d}" for h in range(24)], "trips": per_hour.values})
            column_chart(
                df,
                x="hour",
                y="trips",
                x_title="Hour of day",
                y_title="Trips",
                tooltip=[
                    alt.Tooltip("hour:O", title="Hour"),
                    alt.Tooltip("trips:Q", title="Trips"),
                ],
            )
            if not upcoming.empty:
                nxt = " · ".join(f"{t:%H:%M}" for t in upcoming.head(8))
                st.markdown(f"**Next departures:** {nxt}")
            with st.expander("Full timetable"):
                st.write(" · ".join(f"{t:%H:%M}" for t in departures))
    with c_stops:
        section("Stops", "In order, with scheduled minutes from the first stop.")
        if shape:
            stops = pd.DataFrame(shape.stops)
            stops["stop"] = [
                bilingual_text(n, h)
                + (f", {iso(c)}" if c and str(c).lower() != "nan" else "")
                for n, h, c in zip(
                    stops["name"], stops["name_he"], stops["city"], strict=False
                )
            ]
            stops = stops[["seq", "stop", "code", "minutes"]]
            if mine is not None:
                stops["you"] = [
                    "◉ nearest to you" if i == mine["index"] else "" for i in range(len(stops))
                ]
            st.dataframe(
                stops,
                hide_index=True,
                width="stretch",
                height=min(420, 36 * len(stops) + 40),
                column_config={
                    "seq": st.column_config.NumberColumn("#", width="small"),
                    "stop": st.column_config.TextColumn("Stop", width="large"),
                    "code": st.column_config.TextColumn("Code", width="small"),
                    "minutes": st.column_config.NumberColumn("Min", format="+%d", width="small"),
                    "you": st.column_config.TextColumn("", width="small"),
                },
            )

    # Figures come after the map and timetable so the useful content is at the top.
    if stat_rows is not None:
        stat_tiles(stat_rows)
    if mine_text:
        st.info(mine_text, icon=":material/near_me:")


def _vehicle(kind: str) -> str:
    """What to call one vehicle of this kind of line."""
    if kind == "Light rail":
        return "tram"
    if kind in ("Train", "Metro", "Underground funicular"):
        return "train"
    if kind in ("Cable car",):
        return "cabin"
    if kind == "Shared taxi":
        return "taxi"
    if kind == "Ferry":
        return "ferry"
    return "bus"


def _plural(noun: str) -> str:
    """bus -> buses, ferry -> ferries, train -> trains."""
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


# ---------------------------------------------------------------------------
# Where you are relative to the line
# ---------------------------------------------------------------------------

YOUR_STOP_MAX_KM = 3.0


def _your_stop(shape, here: dict | None) -> dict | None:
    """The stop on this route nearest the visitor: {index, stop, km}."""
    if not here or not shape or not shape.stops:
        return None
    lons = [s["coordinates"][0] for s in shape.stops]
    lats = [s["coordinates"][1] for s in shape.stops]
    dists = distance_km(float(here["lat"]), float(here["lon"]), lats, lons)
    i = int(dists.argmin())
    return {"index": i, "stop": shape.stops[i], "km": float(dists[i])}


def _your_stop_text(
    v: pd.Series, mine: dict, line_pings: pd.DataFrame, here: dict, noun: str
) -> str:
    """Your nearest stop on this variant and when the next one is due there."""
    stop, km = mine["stop"], mine["km"]
    if km > YOUR_STOP_MAX_KM:
        place = stop["name"] + (", " + stop["city"] if stop["city"] else "")
        return (
            f"You're about {format_distance(km)} from this route. Its nearest stop to you is "
            f"{iso(place)}."
        )
    where = f"Your stop: **{iso(stop['name'])}**, {format_distance(km)} from you"
    board = pd.DataFrame()
    if stop.get("stop_id") is not None:
        now = israel_now()
        day = str(v.get("date") or israel_today())[:10]
        try:
            rows = fetch_nearby_arrivals(
                (int(stop["stop_id"]),),
                day,
                now.floor("min") - pd.Timedelta(minutes=2),
                window_min=180,
            )
        except StrideAPIError:
            rows = []
        rows = [r for r in rows if str(r.get("gtfs_ride__gtfs_route_id")) == str(int(v["id"]))]
        board = nearby_departures_board(
            rows,
            (float(here["lat"]), float(here["lon"])),
            now,
            line_pings,
            names=english_names(),
            schedules=fetch_trip_schedules(rows, line_pings),
            lang=current_lang(),
        )
    if board.empty:
        return f"{where}. Nothing more going this way stops there in the next 3 hours."
    b = board.iloc[0]
    nxt = f"a {noun} is due now" if b["next"] == "now" else f"next {noun} in {b['next']}"
    live = f" (live: {b['live'][0].lower() + b['live'][1:]})" if b["live"] else " (scheduled)"
    if b["expected"]:
        eta = "now" if b["expected"] == "now" else f"in {b['expected']}"
        live += f", expected {eta}"
    later = f", then {b['later']}" if b["later"] else ""
    vehicle = b.get("vehicle") if vehicle_prefs()["details"] else ""
    vehicle_text = f" Vehicle: {vehicle}." if vehicle else ""
    return f"{where}: {nxt}{live}{later}.{vehicle_text}"


def _both_ways(
    directions: list[dict],
    shown: int,
    selected: dict,
    live: pd.DataFrame,
    line_pings: pd.DataFrame,
    here: dict | None,
    noun: str,
    now: pd.Timestamp,
) -> list[dict]:
    """The other directions' routes ({to, path}) for the map.

    The direction and variant are chosen in one selector above; this no longer repeats
    them as cards."""
    shapes = street_shapes()
    others: list[dict] = []
    for i, d in enumerate(directions):
        if i == shown:
            continue
        v = d["rows"].iloc[0]
        try:
            shape = fetch_route_shape(int(v["id"]))
        except StrideAPIError:
            shape = None
        # GTFS street shape only; the stop-order path is geometry missing
        # and is not drawn as a normal route line.
        path = shapes.path(v["line_ref"]) if shapes is not None else None
        others.append({"to": v["to_label"], "path": path})
    return others


# ---------------------------------------------------------------------------
# The line map
# ---------------------------------------------------------------------------


def _fit_view(
    points: list[list[float]], width: int = 1100, height: int = 520
) -> tuple[float, float, float]:
    """Centre and zoom that fit [lon, lat] points in a width×height map (deck.gl 512-px tiles)."""
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    lon_span = max(max(lons) - min(lons), 0.005)
    lat_span = max(max(lats) - min(lats), 0.005)
    zoom = (
        min(
            math.log2(width * 360 / (512 * lon_span)),
            math.log2(height * 360 / (512 * lat_span * 1.25)),
        )
        - 0.3
    )
    return (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2, max(6.6, min(15.0, zoom))


def _line_map(
    shape,
    line_ref,
    this_way: pd.DataFrame,
    other_way: pd.DataFrame,
    here: dict | None,
    mine: dict | None,
    departures: pd.Series,
    now: pd.Timestamp,
    line_pings: pd.DataFrame,
    operator: str = "",
    other_paths: list[list[list[float]]] | None = None,
    lookback_min: int = 10,
    prefs: dict | None = None,
    lang: str = "en",
) -> None:
    near = here is not None and mine is not None and mine["km"] <= YOUR_STOP_MAX_KM
    shapes = street_shapes()
    street = shapes.path(line_ref) if shapes is not None else None
    geometry = "gtfs_shape" if street else "missing"
    # Missing geometry: the stop-order path is only a dashed schematic.
    route = street or shape.path
    fit = list(route) + ([[float(here["lon"]), float(here["lat"])]] if near else [])
    lat, lon, zoom = _fit_view(fit)
    now_utc = pd.Timestamp.now(tz="UTC")

    def bus_records(df: pd.DataFrame, color: list[int]) -> list[dict]:
        if df.empty:
            return []
        df = df.reset_index(drop=True)
        tip = bus_tooltip_fields(
            df, now_utc, line_pings, lookback_min,
            show_vehicle=True if prefs is None else bool(prefs.get("details", True)),
            lang=lang,
        )
        return pd.DataFrame(
            {
                "lon": df["lon"],
                "lat": df["lat"],
                "title_html": tip["title_html"],
                "to_html": tip["to_html"],
                "info": tip["info"],
                "color": [color] * len(df),
            }
        ).to_dict("records")

    codes = tuple(s["code"] for s in shape.stops if s.get("code"))
    served = lines_at_stops(codes)
    total = len(shape.stops)
    first_deps = departures.reset_index(drop=True) if not departures.empty else departures

    def next_here(minutes: int | None) -> str:
        """The next three times this line calls at the stop, from the first-stop timetable."""
        if minutes is None or first_deps.empty:
            return ""
        due = first_deps + pd.Timedelta(minutes=int(minutes))
        due = due[due > now].head(3)
        return "Next here: " + ", ".join(f"{t:%H:%M}" for t in due) if len(due) else ""

    stops = [
        {
            "coordinates": s["coordinates"],
            "title_html": bilingual_text(s["name"], s.get("name_he"))
            + (f", {bilingual_text(s['city'])}" if s.get("city") else ""),
            "to_html": f"Stop {s['seq']:,} of {total:,}"
            + (f" · code {s['code']}" if s.get("code") else "")
            + (f" · +{s['minutes']:,} min from the first stop" if s["minutes"] is not None else ""),
            "info": "\n".join(
                t
                for t in (
                    next_here(s["minutes"]),
                    f"Lines here: {served[s['code']]}" if served.get(s.get("code")) else "",
                )
                if t
            ),
        }
        for s in shape.stops
    ]
    buses = bus_records(other_way, hex_to_rgb(MUTED, 220)) + bus_records(
        this_way, hex_to_rgb(HIGHLIGHT, 245)
    )

    layers = [
        # The other way(s), thin and grey under the chosen route.
        pdk.Layer(
            "PathLayer",
            id="other_way",
            data=[{"path": p} for p in other_paths or []],
            get_path="path",
            get_color=hex_to_rgb(MUTED, 170),
            width_min_pixels=2,
            cap_rounded=True,
            joint_rounded=True,
        ),
        pdk.Layer(
            "PathLayer",
            id="route",
            data=[{"path": route}] if geometry == "gtfs_shape" else [],
            get_path="path",
            get_color=hex_to_rgb(OPERATOR_COLORS.get(operator, OTHER_OPERATOR_COLOR), 220),
            width_min_pixels=3,
            cap_rounded=True,
            joint_rounded=True,
        ),
        pdk.Layer(
            "PathLayer",
            id="route_schematic",
            data=(
                [{"path": d} for d in tp.dashed(route, dash_m=70.0, gap_m=50.0)]
                if geometry == "missing" else []
            ),
            get_path="path",
            get_color=hex_to_rgb(OPERATOR_COLORS.get(operator, OTHER_OPERATOR_COLOR), 170),
            width_min_pixels=3,
            cap_rounded=True,
        ),
    ]
    if near:
        # A thin line from you to your stop.
        layers.append(
            pdk.Layer(
                "PathLayer",
                id="walk",
                data=[
                    {
                        "path": [
                            [float(here["lon"]), float(here["lat"])],
                            mine["stop"]["coordinates"],
                        ]
                    }
                ],
                get_path="path",
                get_color=hex_to_rgb(INK, 150),
                width_min_pixels=1.5,
            )
        )
    layers += [
        pdk.Layer(
            "ScatterplotLayer",
            id="stops",
            data=stops,
            get_position="coordinates",
            get_fill_color=hex_to_rgb(SURFACE),
            get_line_color=hex_to_rgb(SERIES_1),
            stroked=True,
            get_radius=30,
            radius_min_pixels=3,
            radius_max_pixels=6,
            line_width_min_pixels=2,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id="buses",
            data=buses,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE),
            stroked=True,
            get_radius=80,
            radius_min_pixels=6,
            radius_max_pixels=10,
            line_width_min_pixels=2,
            pickable=True,
        ),
        *you_are_here_layers(here),
    ]
    map_deck(
        layers,
        lat=lat,
        lon=lon,
        zoom=zoom,
        height=520,
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    st.caption(
        "Route line follows the GTFS street shape (geometry: gtfs_shape)."
        if geometry == "gtfs_shape"
        else "Geometry missing: no GTFS street shape for this line, so the "
        "dashed line is a schematic through the stops in order — not the street."
    )
