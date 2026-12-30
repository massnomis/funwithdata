"""
Race: two trips side by side, and who gets there first.

Each racer has a start and a destination. Both are planned with the Route planner's own
pickers, plan cache and timetable store, leaving at the same minute. A race leaving now
can be judged on live-adjusted arrivals: one shared fetch of the vehicles on both
racers' lines, the same delay maths the planner's Live traffic ETA tab uses
(`trip_planner.leg_delay` / `live_arrival`), applied to both racers alike. A fixed
future start is judged on the timetable, because the vehicles that will run it are not
on the road yet. Either way each racer carries the planner's confidence score, an
optional head start (handicap) can level the race, and the link reopens the same race
(live times are worked out again when it opens, never frozen into the link).

Direction is shown three ways, so colour is never the only signal: a map with
each racer's route polyline and arrows pointing the way the bus travels, the
terminus each ride is heading towards with its next stops in order, and — when
the very vehicle is reporting live — its position and heading. Route lines
follow the GTFS street shapes in the timetable store where it has them; a
stretch with no shape is geometry missing, drawn as a dashed schematic
straight and counted on the page, rather than pretending the line is the
street.

Alerts are in-page only: while this tab stays open the result refreshes and can toast
a lead change or a leave-by time. Nothing is pushed to a closed tab or a phone, and
the page says so. Walking is estimated from straight-line distance, so a race asks no
outside routing service anything.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import json
import math

import pandas as pd
import pydeck as pdk
import streamlit as st
import trip_planner as tp
from api_client import StrideAPIError
from config import INK, LEG_COLORS, LIVE_REFRESH_EVERY, SURFACE, hex_to_rgb
from data_processor import (
    bilingual_text,
    distance_km,
    esc,
    humanize_age,
    latest_per_vehicle,
    vehicle_info_lines,
    vehicle_line,
)
from ui_components import (
    current_lang,
    day_timetable,
    fetch_line_pings_adaptive,
    israel_now,
    israel_today,
    legend,
    map_deck,
    page_intro,
    tooltip_html,
    vehicle_prefs,
)

from modes import route_planner as rp
from modes.route_explorer import _fit_view

QUERY_KEY = "race"
SIG_KEY = "race_sig"  # the choices the visitor pressed Race on
APPLIED_KEY = "race_qp_applied"
SIDES = ("a", "b")
MAX_HANDICAP_MIN = 30
CLOSE_CALL_MIN = 3  # margin at or under this: a small delay could flip it (web /api/race agrees)
LIVE_WINDOW_MIN = 90  # live judging only for starts this close to now
ALERT_WINNER_KEY = "race_alert_winner"
ALERT_SENT_KEY = "race_alert_sent"
SHARE_SUMMARY_KEY = "race_share_summary"


# ---------------------------------------------------------------------------
# Judging (pure)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VehicleNow:
    """The very vehicle for one ride, when it is reporting live."""

    lat: float
    lon: float
    bearing: float | None  # compass degrees the vehicle is heading; None = not reported
    delay_min: float
    age_min: float | None  # age of its last report
    vehicle: dict | None = None  # vehicle_* detail fields, when known


@dataclasses.dataclass(frozen=True)
class RacerResult:
    """One racer's judged arrival and what it rests on.

    `arrive_min` is the arrival the race is judged on (live-adjusted or scheduled);
    `scheduled_arrive_min` is always the timetable one. `delay_min` is the live delay
    folded into `arrive_min` (0 on the timetable basis, or when no vehicle reports).
    """

    option: tp.Option | None
    arrive_min: float | None
    scheduled_arrive_min: int | None
    delay_min: float = 0.0
    confidence: tp.Confidence | None = None
    bases: tuple[str, ...] = ()  # per ride: 'this bus' | 'buses on this line' | 'timetable only'
    missed_change: bool = False  # on live times the change is missed; next vehicle shown
    live: bool = False  # judged on live-adjusted times (even if the delay came out 0)
    vehicles: tuple[VehicleNow | None, ...] = ()  # per ride, the vehicle itself if live


def best_option(options: list[tp.Option]) -> tp.Option | None:
    """Earliest arrival, then the shorter trip, then fewer changes."""
    return min(options, key=lambda o: (o.arrive_min, o.travel_min, o.transfers), default=None)


def judge_arrivals(
    first: float | None,
    second: float | None,
    handicap: tuple[int, int] = (0, 0),
) -> tuple[int | str | None, float | None]:
    """(winner, margin in minutes) on judged arrivals, head starts taken off.

    Winner is 1, 2, "tie" or None when neither has a ride. A racer with a ride beats
    one without; there is no margin then. A head start only moves the judging, never
    the arrivals themselves."""
    arrivals = (first, second)
    effective = [
        None if a is None else a - h for a, h in zip(arrivals, handicap, strict=True)
    ]
    if effective[0] is not None and effective[1] is not None:
        margin = abs(effective[0] - effective[1])
        if not margin:
            return "tie", 0.0
        return (1 if effective[0] < effective[1] else 2), margin
    if effective[0] is not None:
        return 1, None
    if effective[1] is not None:
        return 2, None
    return None, None


def judge(first: tp.Option | None, second: tp.Option | None) -> tuple[int | str | None, int | None]:
    """Scheduled judging of two options, as before: (winner, margin in whole minutes)."""
    winner, margin = judge_arrivals(
        None if first is None else float(first.arrive_min),
        None if second is None else float(second.arrive_min),
    )
    return winner, None if margin is None else int(margin)


def _margin_words(margin: float) -> str:
    return "under a minute" if margin < 1 else f"{round(margin)} min"


def banner_text(first: tp.Option | None, second: tp.Option | None) -> str:
    winner, margin = judge(first, second)
    if winner == "tie":
        return "It's a tie"
    if winner is None:
        return f"No winner: neither has a ride leaving in the next {tp.WAIT_MAX_MIN} minutes"
    if margin is None:
        return (
            f"Racer {winner} wins: Racer {3 - winner} has no ride leaving in the next "
            f"{tp.WAIT_MAX_MIN} minutes"
        )
    return f"Racer {winner} wins by {margin} min"


def smart_banner(
    results: list[RacerResult], handicap: tuple[int, int] = (0, 0)
) -> str:
    """The winner line for judged results, head start named when one is in play."""
    winner, margin = judge_arrivals(
        results[0].arrive_min, results[1].arrive_min, handicap
    )
    if winner == "tie":
        text = "It's a tie"
    elif winner is None:
        text = f"No winner: neither has a ride leaving in the next {tp.WAIT_MAX_MIN} minutes"
    elif margin is None:
        text = (
            f"Racer {winner} wins: Racer {3 - winner} has no ride leaving in the next "
            f"{tp.WAIT_MAX_MIN} minutes"
        )
    else:
        text = f"Racer {winner} wins by {_margin_words(margin)}"
    starts = [f"Racer {n} {h} min" for n, h in enumerate(handicap, 1) if h]
    if starts and winner is not None:
        text += f" (after head start: {', '.join(starts)})"
    return text


def verdict_label(
    margin: float | None, confidences: list[tp.Confidence | None]
) -> str:
    """How much to trust the verdict, in words (never colour alone)."""
    if margin is None:
        return "Only one racer has a ride, so there is no margin to argue about."
    if margin <= CLOSE_CALL_MIN:
        return "Too close to call: a small delay could flip it."
    scores = [c.score for c in confidences if c is not None]
    if scores and min(scores) < tp.MEDIUM_AT:
        return "Low confidence in at least one trip: treat the winner as a guide, not a promise."
    if margin >= 10 and scores and min(scores) >= tp.HIGH_AT:
        return "Clear favourite on the times and the live picture behind them."
    return "Likely winner, not a certain one: delays on the day can still move it."


def suggested_handicap(
    first: float | None, second: float | None
) -> tuple[int, int] | None:
    """(racer, minutes) of head start that would tie the race, capped at the slider.

    None when either racer has no ride or they already tie. A gap wider than
    MAX_HANDICAP_MIN suggests the cap and the caller says it still leaves a gap."""
    if first is None or second is None or first == second:
        return None
    behind = 1 if first > second else 2
    return behind, min(MAX_HANDICAP_MIN, round(abs(first - second)))


def alert_messages(
    previous_winner: int | str | None,
    winner: int | str | None,
    leave_mins: list[int | None],
    now_min: float,
) -> list[tuple[str, str]]:
    """In-page alerts worth showing now, as (dedupe key, words). Pure.

    A lead change between the two racers, and each racer's leave-by moment
    (within 5 minutes, then due). The caller toasts each key once."""
    out: list[tuple[str, str]] = []
    if previous_winner in (1, 2) and winner in (1, 2) and winner != previous_winner:
        out.append(
            (f"lead:{previous_winner}->{winner}", f"Lead change: Racer {winner} is ahead now.")
        )
    for number, leave in enumerate(leave_mins, 1):
        if leave is None:
            continue
        left = leave - now_min
        if 0 < left <= 5:
            out.append(
                (
                    f"leave-soon:{number}:{leave}",
                    f"Racer {number}: leave by {tp.clock(leave)} ({round(left)} min to go).",
                )
            )
        elif -2 <= left <= 0:
            out.append(
                (f"leave-now:{number}:{leave}", f"Racer {number}: time to leave ({tp.clock(leave)}).")
            )
    return out


# ---------------------------------------------------------------------------
# Results: scheduled, or live-adjusted with one shared fetch
# ---------------------------------------------------------------------------


def _change_slacks(stops, option: tp.Option) -> list[float]:
    """Minutes to spare at each change, after the straight-line walk estimate."""
    slacks = []
    for a, b in zip(option.legs, option.legs[1:], strict=False):
        km = float(
            distance_km(
                stops["lat"].iat[a.alight_stop],
                stops["lon"].iat[a.alight_stop],
                stops["lat"].iat[b.board_stop],
                stops["lon"].iat[b.board_stop],
            )
        )
        slacks.append(b.board_min - a.alight_min - tp.walk_min_exact(km))
    return slacks


def _confidence(
    stops, option: tp.Option, bases: list[tp.LegBasis], depart_min: int
) -> tp.Confidence:
    return tp.confidence_score(
        bases,
        _change_slacks(stops, option),
        walk_estimated=True,  # race walks are straight-line estimates, said on the page
        catchable=option.leave_min >= depart_min,
    )


def scheduled_results(
    stops, options: list[tp.Option | None], depart_min: int
) -> list[RacerResult]:
    """Timetable judging: confidence rests on changes and walks, no live vehicle."""
    out = []
    for option in options:
        if option is None:
            out.append(RacerResult(None, None, None))
            continue
        bases = [tp.LegBasis() for _ in option.legs]
        out.append(
            RacerResult(
                option=option,
                arrive_min=float(option.arrive_min),
                scheduled_arrive_min=option.arrive_min,
                confidence=_confidence(stops, option, bases, depart_min),
                bases=tuple(b.basis for b in bases),
            )
        )
    return out


def _vehicle_now(pings, leg: tp.Leg, buses, delay: float, age: float | None) -> VehicleNow | None:
    """Position and heading of the vehicle on this very trip, from its latest ping.

    The feed sends bearing 0 both for due north and for not known (see the live
    map), so 0 is reported as no heading rather than a confident north."""
    mine = buses[buses["trip"] == leg.trip]
    if mine.empty:
        return None
    row = mine.iloc[0]
    bearing = None
    if not pings.empty and "bearing" in pings.columns and "vehicle" in pings.columns:
        ping = latest_per_vehicle(pings[pings["vehicle"] == row["vehicle"]])
        if not ping.empty:
            value = ping["bearing"].iloc[0]
            if value is not None and not pd.isna(value) and float(value) != 0:
                bearing = float(value) % 360
    return VehicleNow(
        lat=float(row["lat"]), lon=float(row["lon"]), bearing=bearing,
        delay_min=float(delay), age_min=age,
        vehicle={c: row.get(c) for c in row.index if str(c).startswith("vehicle_")},
    )


def live_results(
    table,
    stops,
    index: tp.StopIndex,
    options: list[tp.Option | None],
    depart_min: int,
    *,
    fetch=None,
    now: pd.Timestamp | None = None,
) -> tuple[list[RacerResult], str | None, str | None]:
    """Live-adjusted judging for both racers from one shared vehicle fetch.

    Returns (results, freshness words, error words). On a fetch failure the results
    fall back to the timetable and the error is returned to be shown: a race is never
    dressed up as live when the live picture could not be read. Identical lines on
    both racers are fetched and matched once."""
    fetch = fetch_line_pings_adaptive if fetch is None else fetch
    route_ids = sorted(
        {
            int(table.routes["route_id"].iat[leg.route])
            for option in options
            if option is not None
            for leg in option.legs
        }
    )
    if not route_ids:
        return scheduled_results(stops, options, depart_min), None, None
    try:
        pings, lookback, newest_age_s = fetch(tuple(route_ids), 10)
    except StrideAPIError:
        return (
            scheduled_results(stops, options, depart_min),
            None,
            "Live vehicles could not be read just now, so this race is judged on the "
            "timetable until they can.",
        )
    now_utc = pd.Timestamp.now(tz="UTC") if now is None else now
    by_route: dict[int, pd.DataFrame] = {}

    def buses_for(route: int) -> pd.DataFrame:
        if route not in by_route:
            route_id = int(table.routes["route_id"].iat[route])
            mine = pings[pings["line_ref"] == route_id] if not pings.empty else pings
            by_route[route] = tp.bus_delays(
                table, index, route, latest_per_vehicle(mine), "Asia/Jerusalem"
            )
        return by_route[route]

    out: list[RacerResult] = []
    for option in options:
        if option is None:
            out.append(RacerResult(None, None, None, live=True))
            continue
        delays: list[tuple[float, str]] = []
        bases: list[tp.LegBasis] = []
        vehicles: list[VehicleNow | None] = []
        for leg in option.legs:
            buses = buses_for(leg.route)
            delay, basis = tp.leg_delay(leg, buses)
            delays.append((delay, basis))
            seen = buses[buses["trip"] == leg.trip] if basis == "this bus" else buses
            age = (
                float((now_utc - seen["recorded_at_time"].max()).total_seconds() / 60)
                if basis != "timetable only" and not seen.empty
                else None
            )
            bases.append(tp.LegBasis(basis, age))
            vehicles.append(
                _vehicle_now(pings, leg, buses, delay, age) if basis == "this bus" else None
            )
        eta = tp.live_arrival(table, index, option, delays, stops)
        out.append(
            RacerResult(
                option=option,
                arrive_min=float(eta.arrive_min),
                scheduled_arrive_min=option.arrive_min,
                delay_min=float(eta.delta_min),
                confidence=_confidence(stops, option, bases, depart_min),
                bases=tuple(b.basis for b in bases),
                missed_change=any(leg.missed for leg in eta.legs),
                live=True,
                vehicles=tuple(vehicles),
            )
        )
    freshness = f"vehicles from the last {lookback} min"
    if newest_age_s is not None:
        freshness += f", newest report {humanize_age(newest_age_s)}"
    return out, freshness, None



# ---------------------------------------------------------------------------
# Direction: which way each bus is going
# ---------------------------------------------------------------------------

_COMPASS = ("north", "north-east", "east", "south-east",
            "south", "south-west", "west", "north-west")


def compass_words(bearing: float) -> str:
    """Compass direction in words for a heading in degrees (0 = north)."""
    return _COMPASS[round((bearing % 360) / 45) % 8]


def leg_stops(table, stops, leg: tp.Leg) -> list[tuple[int, int, str]]:
    """(stop index, scheduled minute, name) from boarding to alighting, in order."""
    return [
        (int(table.stop[r]), int(table.minute[r]), rp._stop_name(stops, int(table.stop[r])))
        for r in range(leg.board_row, leg.alight_row + 1)
    ]


def leg_terminus(table, stops, index: tp.StopIndex, leg: tp.Leg) -> str:
    """Where this ride's trip ends: the direction sign on the bus, in words."""
    last_row = int(index.bounds[leg.trip + 1]) - 1
    return rp._stop_name(stops, int(table.stop[last_row]))


def direction_words(table, stops, index: tp.StopIndex, leg: tp.Leg) -> str:
    """'towards <terminus> · next stops: A 10:12 → B 10:15' for one ride."""
    stops_on_ride = leg_stops(table, stops, leg)
    nxt = stops_on_ride[1:4]
    words = f"towards {leg_terminus(table, stops, index, leg)}"
    if nxt:
        words += " · next stops: " + " → ".join(
            f"{name} {tp.clock(minute)}" for _stop, minute, name in nxt
        )
        if len(stops_on_ride) > 4:
            words += f" → … → {stops_on_ride[-1][2]} {tp.clock(stops_on_ride[-1][1])}"
    return words


def shape_coverage(table, leg: tp.Leg) -> tuple[int, int]:
    """(stretches with a GTFS street shape, stretches in all) for one ride.

    A stretch counts only where the store's pair_shaped flag says its path
    was cut from a GTFS shape. (`pair` >= 0 alone only means the stretch
    exists; its stored coords may be the straight stop ends.) The rest are
    geometry missing, drawn dashed schematic and counted here."""
    segments = tp.leg_segments(table, table.stops, leg)
    return sum(1 for _p, g in segments if g == "gtfs_shape"), len(segments)


def arrow_marks(path: list[list[float]]) -> list[dict]:
    """Direction arrows along a [lon, lat] polyline: points with a deck angle.

    Bearings are compass degrees of travel; deck's TextLayer angle is
    -bearing for a ▲ glyph (the live map's heading pattern). Arrows are
    spaced by distance along the path, one per ~2 km, at most eight."""
    if len(path) < 2:
        return []
    legs = []
    total = 0.0
    for a, b in zip(path, path[1:], strict=False):
        km = float(distance_km(a[1], a[0], b[1], b[0]))
        if km > 0:
            legs.append((a, b, km, total))
            total += km
    if not legs or total <= 0:
        return []
    count = max(1, min(8, round(total / 2)))
    marks = []
    for i in range(count):
        at = total * (i + 0.5) / count
        for a, b, km, start in legs:
            if start <= at <= start + km:
                t = (at - start) / km
                lon = a[0] + t * (b[0] - a[0])
                lat = a[1] + t * (b[1] - a[1])
                east = (b[0] - a[0]) * math.cos(math.radians((a[1] + b[1]) / 2))
                bearing = math.degrees(math.atan2(east, b[1] - a[1])) % 360
                marks.append(
                    {
                        "coordinates": [lon, lat],
                        "angle": -bearing,
                        "bearing": bearing,
                        "arrow": "▲",
                    }
                )
                break
    return marks


def _race_map(table, stops, ends: list[tp.Place], results: list[RacerResult]) -> None:
    """Both routes on one map: polyline per ride, arrows the way the bus goes,
    stops in order, get-on/get-off rings, and live vehicles with headings."""
    if not any(r.option is not None for r in results):
        return
    legend(
        "Which way each bus goes",
        [
            ("Racer 1 route, solid = GTFS street shape (arrows: way it travels)",
             LEG_COLORS[0], "line"),
            ("Racer 2 route, solid = GTFS street shape (arrows: way it travels)",
             LEG_COLORS[1], "line"),
            ("Geometry missing: dashed schematic straight, direction only", INK, "line"),
            ("Get on / get off", INK, "ring"),
        ],
    )
    lat, lon = stops["lat"].to_numpy(), stops["lon"].to_numpy()
    layers: list[pdk.Layer] = []
    stop_dots, key_stops, arrows, vehicles, fit = [], [], [], [], []
    shaped = stretches = 0
    for number, result in enumerate(results, 1):
        if result.option is None:
            continue
        rgb = hex_to_rgb(LEG_COLORS[number - 1])
        for leg_i, leg in enumerate(result.option.legs):
            segments = tp.leg_segments(table, stops, leg)
            solid, schematic, path = [], [], []
            for seg, geometry in segments:
                fit += seg
                path.extend(seg if not path else seg[1:])
                if geometry == "gtfs_shape":
                    solid.append({"path": seg})
                else:  # geometry missing: dashed schematic, never normal
                    schematic += [
                        {"path": d} for d in tp.dashed(seg, dash_m=70.0, gap_m=50.0)
                    ]
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id=f"race{number}_leg{leg_i}",
                    data=solid,
                    get_path="path",
                    get_color=rgb + [230],
                    width_min_pixels=5,
                    cap_rounded=True,
                    joint_rounded=True,
                )
            )
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    id=f"race{number}_leg{leg_i}_schematic",
                    data=schematic,
                    get_path="path",
                    get_color=rgb + [170],
                    width_min_pixels=3,
                    cap_rounded=True,
                )
            )
            have = sum(1 for _p, g in segments if g == "gtfs_shape")
            shaped += have
            stretches += len(segments)
            for mark in arrow_marks(path):
                arrows.append({**mark, "color": rgb})
            for r in range(leg.board_row, leg.alight_row + 1):
                stop = int(table.stop[r])
                row = {
                    "coordinates": [float(lon[stop]), float(lat[stop])],
                    "color": rgb,
                    "title_html": bilingual_text(
                        stops["name_en"].iat[stop], stops["name"].iat[stop]
                    ),
                    "to_html": f"Racer {number} · {rp._ride(table, leg.route)} · "
                    f"{tp.clock(table.minute[r])}",
                    "info": "",
                }
                if r == leg.board_row:
                    key_stops.append({**row, "info": f"Racer {number} gets on here"})
                elif r == leg.alight_row:
                    key_stops.append({**row, "info": f"Racer {number} gets off here"})
                else:
                    stop_dots.append(row)
            vehicle = result.vehicles[leg_i] if leg_i < len(result.vehicles) else None
            if vehicle is not None:
                heading = (
                    f"heading {compass_words(vehicle.bearing)}"
                    if vehicle.bearing is not None
                    else "heading not reported"
                )
                vehicles.append(
                    {
                        "coordinates": [vehicle.lon, vehicle.lat],
                        "color": rgb,
                        "angle": -(vehicle.bearing or 0),
                        "arrow": "▲" if vehicle.bearing is not None else "",
                        "label": str(number),
                        "title_html": f"Racer {number} vehicle now",
                        "to_html": f"{rp._ride(table, leg.route)} · {heading} · "
                        f"{vehicle.delay_min:+.0f} min against its timetable",
                        "info": "\n".join(
                            [
                                f"Last report {humanize_age(vehicle.age_min * 60)}"
                                if vehicle.age_min is not None
                                else "",
                                *vehicle_info_lines(
                                    vehicle.vehicle or {},
                                    show=vehicle_prefs()["details"],
                                    accessible_only=vehicle_prefs()["accessible_only"],
                                    electric_only=vehicle_prefs()["electric_only"],
                                    lang=current_lang(),
                                ),
                            ]
                        ).strip(),
                    }
                )
                fit.append([vehicle.lon, vehicle.lat])
    end_labels = []
    for number in (1, 2):
        for place, role in (
            (ends[2 * number - 2], f"{number} start"),
            (ends[2 * number - 1], f"{number} finish"),
        ):
            end_labels.append(
                {
                    "coordinates": [place.lon, place.lat],
                    "label": role,
                    "title_html": bilingual_text(place.label),
                    "to_html": f"Racer {role}",
                    "info": "",
                }
            )
            fit.append([place.lon, place.lat])
    if not fit:
        return
    lat_c, lon_c, zoom = _fit_view(fit, height=420)
    layers += [
        pdk.Layer(
            "ScatterplotLayer", id="race_stops", data=stop_dots,
            get_position="coordinates", get_fill_color=hex_to_rgb(SURFACE),
            get_line_color="color", stroked=True, get_radius=25,
            radius_min_pixels=2, radius_max_pixels=5,
            line_width_min_pixels=1.5, pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer", id="race_key_stops", data=key_stops,
            get_position="coordinates", get_fill_color="color",
            get_line_color=hex_to_rgb(INK), stroked=True, get_radius=40,
            radius_min_pixels=7, radius_max_pixels=9,
            line_width_min_pixels=3, pickable=True,
        ),
        pdk.Layer(
            "TextLayer", id="race_arrows", data=arrows,
            get_position="coordinates", get_text="arrow", get_angle="angle",
            get_color="color", get_size=16, character_set='"auto"',
            outline_width=3, outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True}, pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer", id="race_vehicles", data=vehicles,
            get_position="coordinates", get_fill_color="color",
            get_line_color=hex_to_rgb(SURFACE), stroked=True, get_radius=80,
            radius_min_pixels=9, radius_max_pixels=13,
            line_width_min_pixels=2, pickable=True,
        ),
        pdk.Layer(
            "TextLayer", id="race_vehicle_headings", data=vehicles,
            get_position="coordinates", get_text="arrow", get_angle="angle",
            get_color=hex_to_rgb(SURFACE), get_size=13, character_set='"auto"',
            font_settings={"sdf": True}, pickable=False,
        ),
        pdk.Layer(
            "TextLayer", id="race_end_labels", data=end_labels,
            get_position="coordinates", get_text="label",
            get_color=hex_to_rgb(INK), get_size=12,
            get_pixel_offset=[0, -14], character_set='"auto"',
            outline_width=3, outline_color=hex_to_rgb(SURFACE),
            font_settings={"sdf": True}, pickable=True,
        ),
    ]
    map_deck(
        layers, lat=lat_c, lon=lon_c, zoom=zoom, height=420, key="race_map",
        tooltip=tooltip_html([("", "{to_html}"), ("", "{info}")], title="{title_html}"),
    )
    if stretches and shaped == stretches:
        st.caption(
            "Route lines follow GTFS street shapes (geometry: gtfs_shape); "
            "arrows point the way each bus travels, stops are in order."
        )
    elif stretches:
        st.caption(
            f"Route lines follow GTFS street shapes on {shaped} of {stretches} "
            "stop-to-stop stretches; the rest are geometry missing and drawn as "
            "a dashed schematic straight, so those parts show direction from the "
            "stop order, not the street the bus takes."
        )


# ---------------------------------------------------------------------------
# Share links (v1 links still open; v2 adds the head start)
# ---------------------------------------------------------------------------


def _valid_handicap(value: object) -> tuple[int, int] | None:
    if value is None:
        return (0, 0)
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(
            isinstance(h, int) and not isinstance(h, bool) and 0 <= h <= MAX_HANDICAP_MIN
            for h in value
        )
    ):
        return (value[0], value[1])
    return None


def encode_race(
    places: list[tp.Place],
    leave_at: str | None,
    handicap: tuple[int, int] = (0, 0),
) -> str:
    """The four stops (coarsened like the planner's links), leave time and head start."""
    data = {
        "p": [
            {
                "label": p.label,
                "lat": round(p.lat, rp.COORD_PLACES),
                "lon": round(p.lon, rp.COORD_PLACES),
            }
            for p in places
        ],
        "t": leave_at,
        "h": list(handicap),
    }
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_race_full(
    text: str,
) -> tuple[list[tp.Place], dt.time | None, tuple[int, int]] | None:
    """Read a ?race= link; None for anything malformed or outside Israel.

    Links shared before head starts existed carry no "h" and open with none."""
    try:
        data = json.loads(base64.urlsafe_b64decode(text.encode("ascii")).decode("utf-8"))
        places = data["p"]
        if len(places) != 4 or not all(rp._valid_place(p) and "lat" in p for p in places):
            return None
        handicap = _valid_handicap(data.get("h"))
        if handicap is None:
            return None
        leave_at = None if data.get("t") is None else dt.time.fromisoformat(data["t"])
        return (
            [tp.Place(str(p.get("label", "")), float(p["lat"]), float(p["lon"])) for p in places],
            leave_at,
            handicap,
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def decode_race(text: str) -> tuple[list[tp.Place], dt.time | None] | None:
    decoded = decode_race_full(text)
    return None if decoded is None else (decoded[0], decoded[1])


def same_plan(first: str | None, second: str | None) -> bool:
    """Same stops and leave time, whatever the head start: no re-press needed to
    re-judge a race after moving the head-start controls."""
    if not first or not second:
        return False
    a, b = decode_race_full(first), decode_race_full(second)
    if a is None or b is None:
        return first == second
    return a[1] == b[1] and [
        (p.label, p.lat, p.lon) for p in a[0]
    ] == [(p.label, p.lat, p.lon) for p in b[0]]


def _picker_key(number: int, side: str) -> str:
    return f"race{number}{side}"


def _set_ends(places: list[tp.Place]) -> None:
    keys = [_picker_key(n, side) for n in (1, 2) for side in SIDES]
    for key, place in zip(keys, places, strict=True):
        st.session_state[f"{key}_q"] = place


def _restore() -> bool:
    """Put a shared race into the widgets (before they are drawn). True when one was applied."""
    shared = st.query_params.get(QUERY_KEY)
    if not shared or shared == st.session_state.get(APPLIED_KEY):
        return False
    race = decode_race_full(shared)
    if race is None:
        return False
    places, leave_at, handicap = race
    _set_ends(places)
    st.session_state["race_when"] = "Now" if leave_at is None else "Leave at"
    st.session_state["race_judge"] = "Live-adjusted" if leave_at is None else "Scheduled"
    if leave_at is not None:
        st.session_state["race_time"] = leave_at
    who = "No head start"
    if handicap[0]:
        who = "Racer 1"
    elif handicap[1]:
        who = "Racer 2"
    st.session_state["race_hc_who"] = who
    st.session_state["race_hc_min"] = max(handicap) or 5
    st.session_state[APPLIED_KEY] = shared
    return True


# ---------------------------------------------------------------------------
# Rematch (callbacks: widget state changes before the rerun draws them)
# ---------------------------------------------------------------------------


def _rematch_swap(ends: list[tp.Place], leave_at: str | None, handicap: tuple[int, int]) -> None:
    swapped = [ends[2], ends[3], ends[0], ends[1]]
    _set_ends(swapped)
    st.session_state["race_hc_who"] = (
        "Racer 2" if handicap[0] else "Racer 1" if handicap[1] else "No head start"
    )
    st.session_state[SIG_KEY] = encode_race(swapped, leave_at, (handicap[1], handicap[0]))


def _rematch_reverse(ends: list[tp.Place], leave_at: str | None, handicap: tuple[int, int]) -> None:
    reversed_ends = [ends[1], ends[0], ends[3], ends[2]]
    _set_ends(reversed_ends)
    st.session_state[SIG_KEY] = encode_race(reversed_ends, leave_at, handicap)


def _rematch_now(ends: list[tp.Place], handicap: tuple[int, int]) -> None:
    st.session_state["race_when"] = "Now"
    st.session_state["race_judge"] = "Live-adjusted"
    st.session_state[SIG_KEY] = encode_race(ends, None, handicap)


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def render() -> None:
    restored = _restore()
    page_intro("Race", "Two trips, one winner: who gets there first?")
    today = israel_today()
    loaded = day_timetable(today)
    if loaded is None:
        st.warning(
            "Today's timetable is still being built (it takes a few minutes the first time). "
            "Try again shortly.",
            icon="⏳",
        )
        return
    table, stops = loaded

    ends: list[tp.Place | None] = []
    for number, column in zip((1, 2), st.columns(2, gap="medium"), strict=True):
        with column.container(border=True):
            st.markdown(f"**Racer {number}**")
            for side, word in zip(SIDES, ("start", "destination"), strict=True):
                ends.append(
                    rp._place_picker(
                        f"Racer {number} {word}",
                        _picker_key(number, side),
                        "race",
                        today,
                        stops,
                        None,
                        end=f"Racer {number} {word}",
                    )
                )

    when = st.radio("Both leave", ["Now", "Leave at"], horizontal=True, key="race_when")
    now = israel_now()
    now_min = now.hour * 60 + now.minute
    depart_min, leave_at = now_min, None
    if when == "Leave at":
        picked = st.time_input("Time", value=now.floor("15min").time(), key="race_time", step=900)
        depart_min, leave_at = picked.hour * 60 + picked.minute, f"{picked:%H:%M}"

    can_live = -5 <= depart_min - now_min <= LIVE_WINDOW_MIN
    judge_by = st.radio(
        "Judge by",
        ["Live-adjusted", "Scheduled"],
        # Leaving now defaults to live; a fixed start defaults to the timetable
        # (switchable while it is close enough for live vehicles to mean anything).
        index=0 if when == "Now" else 1,
        horizontal=True,
        key="race_judge",
        disabled=not can_live,
        help="Live-adjusted adds the delay of the vehicles on both racers' lines right "
        "now, the same way for both. It needs a start close to now; a fixed future "
        "start is judged on the timetable.",
    )
    live = can_live and judge_by == "Live-adjusted"
    if not can_live:
        st.caption(
            "This start is too far from now for live vehicles to say anything about it, "
            "so the race is judged on the scheduled timetable."
        )

    hc_who = st.selectbox(
        "Head start (handicap)",
        ["No head start", "Racer 1", "Racer 2"],
        key="race_hc_who",
        help="Minutes taken off that racer's judged arrival to level the race. "
        "The trips themselves do not change.",
    )
    hc_min = st.slider(
        "Head start minutes",
        0,
        MAX_HANDICAP_MIN,
        5,
        key="race_hc_min",
        disabled=hc_who == "No head start",
    )
    handicap = (
        hc_min if hc_who == "Racer 1" else 0,
        hc_min if hc_who == "Racer 2" else 0,
    )
    alerts_on = st.checkbox(
        "In-page alerts while this tab stays open",
        key="race_alerts",
        help="Toast a lead change or a leave-by time on this page. Nothing is sent to "
        "a closed tab or a phone: there is no push behind this.",
    )

    ready = all(p is not None for p in ends)
    same = ready and any(ends[i].label == ends[i + 1].label for i in (0, 2))
    if same:
        st.warning("Each racer needs a different start and destination.")
    signature = encode_race(ends, leave_at, handicap) if ready and not same else None
    pressed = st.button(
        "Race", icon=":material/sports_score:", type="primary", key="race_go",
        disabled=signature is None,
    )
    if signature and (pressed or restored):
        st.session_state[SIG_KEY] = signature
    if signature is None or not same_plan(st.session_state.get(SIG_KEY), signature):
        if signature and st.session_state.get(SIG_KEY):
            st.caption("Stops or leave time changed: press Race to run the new race.")
        return
    st.query_params[QUERY_KEY] = signature
    st.session_state[APPLIED_KEY] = signature
    places = [p for p in ends if p is not None]

    _result(
        today,
        table.version,
        places,
        leave_at,
        handicap,
        live=live,
        alerts_on=alerts_on,
    )

    st.markdown("**Rematch**")
    c1, c2, c3 = st.columns(3, gap="small")
    c1.button(
        "Swap racers", key="race_swap", width="stretch",
        on_click=_rematch_swap, args=(places, leave_at, handicap),
    )
    c2.button(
        "Reverse both trips", key="race_reverse", width="stretch",
        on_click=_rematch_reverse, args=(places, leave_at, handicap),
    )
    c3.button(
        "Rematch now", key="race_rematch_now", width="stretch",
        on_click=_rematch_now, args=(places, handicap),
        help="Same trips, leaving at the current minute.",
    )

    with st.expander("Share this race", expanded=False):
        link = f"https://bus.ziondata.link/race?{QUERY_KEY}={signature}"
        st.code(link, language=None)
        summary = st.session_state.get(SHARE_SUMMARY_KEY)
        if summary:
            st.code(f"{summary}\n{link}", language=None)
        st.caption(
            "The link carries the four stops, the leave time and any head start. "
            "Live times are worked out again when it opens, so a shared race is "
            "re-judged on the vehicles then, not frozen at sharing time."
        )


@st.fragment(run_every=LIVE_REFRESH_EVERY)
def _result(
    today: str,
    version: str,
    ends: list[tp.Place],
    leave_at: str | None,
    handicap: tuple[int, int],
    *,
    live: bool,
    alerts_on: bool,
) -> None:
    """Banner and cards; refreshes itself so a live race and its alerts stay current.

    Planning rides the planner's 60-second cache, and the live fetch is the shared
    cached one, so the refresh does not mean a fresh upstream call per visitor."""
    loaded = day_timetable(today)
    if loaded is None:
        return
    table, stops = loaded
    now = israel_now()
    now_min = now.hour * 60 + now.minute + now.second / 60
    if leave_at is None:
        depart_min = now.hour * 60 + now.minute
    else:
        picked = dt.time.fromisoformat(leave_at)
        depart_min = picked.hour * 60 + picked.minute
    best = [
        best_option(
            rp._options(today, version, ends[i], ends[i + 1], depart_min, streets=False)
        )
        for i in (0, 2)
    ]
    index = rp._index_for(today, version)
    if live:
        results, freshness, error = live_results(table, stops, index, best, depart_min)
    else:
        results, freshness, error = scheduled_results(stops, best, depart_min), None, None
    winner, margin = judge_arrivals(results[0].arrive_min, results[1].arrive_min, handicap)
    banner = smart_banner(results, handicap)
    (st.success if winner is not None else st.info)(
        f"**{banner}**", icon=":material/sports_score:"
    )
    st.caption(verdict_label(margin, [r.confidence for r in results]))
    if error:
        st.warning(error, icon=":material/sensors_off:")
    elif live:
        st.caption(
            f"Live-adjusted arrivals, both leaving at {tp.clock(depart_min)}: the delay "
            f"of the vehicles on each line ({freshness}) added to the timetable, the "
            "same way for both racers. Prototype estimate; early vehicles count as on "
            "time, and walking is estimated from straight-line distance."
        )
    else:
        st.caption(
            f"Scheduled timetable times, both leaving at {tp.clock(depart_min)}. Live "
            "delays are not included. Walking is estimated from straight-line distance."
        )
    suggestion = suggested_handicap(results[0].arrive_min, results[1].arrive_min)
    if suggestion and not any(handicap):
        racer, minutes = suggestion
        gap = abs((results[0].arrive_min or 0) - (results[1].arrive_min or 0))
        tail = " (the most the control allows; a gap would remain)" if gap > minutes else ""
        st.caption(
            f"Fair handicap: a {minutes} min head start for Racer {racer} would tie "
            f"this race{tail}. Set it under Head start above."
        )
    _alerts(results, winner, now_min, alerts_on)
    for number, column in zip((1, 2), st.columns(2, gap="medium"), strict=True):
        with column.container(border=True):
            origin, destination = ends[2 * number - 2], ends[2 * number - 1]
            _card(
                table, stops, index, number, origin, destination,
                results[number - 1], depart_min, handicap[number - 1],
            )
    _race_map(table, stops, ends, results)
    basis = "live-adjusted" if live and not error else "scheduled"
    st.session_state[SHARE_SUMMARY_KEY] = (
        f"Race: {ends[0].label} → {ends[1].label} vs {ends[2].label} → {ends[3].label}. "
        f"{banner} ({basis}, leaving {tp.clock(depart_min)})."
    )


def _alerts(
    results: list[RacerResult],
    winner: int | str | None,
    now_min: float,
    alerts_on: bool,
) -> None:
    """Toast lead changes and leave-by moments, once each, on this page only."""
    previous = st.session_state.get(ALERT_WINNER_KEY)
    sent: set[str] = st.session_state.setdefault(ALERT_SENT_KEY, set())
    leave_mins = [
        None if r.option is None else r.option.leave_min for r in results
    ]
    for key, words in alert_messages(previous, winner, leave_mins, now_min):
        if alerts_on and key not in sent:
            sent.add(key)
            st.toast(words, icon=":material/sports_score:")
            st.warning(words, icon=":material/notifications_active:")
    # Track the leader even with alerts off, so switching them on mid-race
    # does not toast a lead change that already happened.
    st.session_state[ALERT_WINNER_KEY] = winner


_BASIS_WORDS = {
    "this bus": "the very vehicle, live",
    "buses on this line": "other vehicles on this line, live",
    "timetable only": "timetable only, no live vehicle",
}


def _card(table, stops, index: tp.StopIndex, number: int, origin: tp.Place,
          destination: tp.Place, result: RacerResult, depart_min: int,
          head_start: int) -> None:
    option = result.option
    st.markdown(f"**Racer {number}** · {esc(origin.label)} → {esc(destination.label)}")
    if result.live:
        st.badge("Live-adjusted", icon=":material/sensors:", color="green")
    else:
        st.badge("Scheduled", icon=":material/schedule:", color="gray")
    if option is None or result.arrive_min is None:
        st.markdown(f"No ride found leaving in the next {tp.WAIT_MAX_MIN} minutes.")
        return
    delta = None
    if result.live and result.scheduled_arrive_min is not None:
        late = round(result.arrive_min - result.scheduled_arrive_min)
        delta = f"{late:+d} min vs scheduled" if late else "on scheduled time"
    st.metric(
        "Arrives",
        tp.clock(result.arrive_min),
        delta=delta,
        delta_color="inverse" if delta and delta.startswith("+") else "off",
        help="Judged arrival at the destination, the last walk included"
        + ("; live delay added to the timetable." if result.live else "."),
    )
    if head_start:
        st.markdown(
            f"Counts as **{tp.clock(result.arrive_min - head_start)}** after the "
            f"{head_start} min head start."
        )
    if result.confidence is not None:
        st.markdown(
            f"Confidence: {result.confidence.icon} **{result.confidence.level}** "
            f"({result.confidence.score}/100)"
        )
        with st.expander("Why this confidence?"):
            st.markdown("\n".join(f"- {r}" for r in result.confidence.reasons))
    if result.missed_change:
        st.warning(
            "On the live times this racer misses the change, so the second ride "
            "shown is the next vehicle on that line.",
            icon=":material/warning:",
        )
    st.markdown(
        f"{round(result.arrive_min - depart_min)} min from the start: leave "
        f"**{tp.clock(option.leave_min)}**, {option.travel_min} min on the way by the "
        f"timetable, {option.transfers} change{'' if option.transfers == 1 else 's'}."
    )
    for leg_i, (leg, basis) in enumerate(zip(option.legs, result.bases, strict=False)):
        st.markdown(
            f"- **{esc(rp._ride(table, leg.route))}** {tp.clock(leg.board_min)} "
            f"{esc(rp._stop_name(stops, leg.board_stop))} → {tp.clock(leg.alight_min)} "
            f"{esc(rp._stop_name(stops, leg.alight_stop))}"
            + (f" · {_BASIS_WORDS.get(basis, basis)}" if result.live else "")
        )
        st.caption(f"Direction: {esc(direction_words(table, stops, index, leg))}")
        vehicle = result.vehicles[leg_i] if leg_i < len(result.vehicles) else None
        if vehicle is not None:
            heading = (
                f"heading {compass_words(vehicle.bearing)} ({vehicle.bearing:.0f}°)"
                if vehicle.bearing is not None
                else "heading not reported"
            )
            age = (
                f", last report {humanize_age(vehicle.age_min * 60)}"
                if vehicle.age_min is not None
                else ""
            )
            prefs = vehicle_prefs()
            detail = (
                vehicle_line(vehicle.vehicle or {}, current_lang())
                if prefs["details"]
                else ""
            )
            detail_text = f" {detail}." if detail else ""
            st.caption(
                f"Vehicle now: {heading}{age}; it is marked on the map below.{detail_text}"
            )
        with st.expander(f"Stops on this ride, in order ({rp._ride(table, leg.route)})"):
            rows = leg_stops(table, stops, leg)
            for pos, (_stop, minute, name) in enumerate(rows):
                mark = (
                    " — get on here" if pos == 0
                    else " — get off here" if pos == len(rows) - 1
                    else ""
                )
                st.markdown(f"{pos + 1}. {tp.clock(minute)} {esc(name)}{mark}")
