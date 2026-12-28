"""
Race: two trips side by side, and who gets there first by today's timetable.

Each racer has a start and a destination. Both are planned with the Route planner's own
pickers, plan cache and timetable store, leaving at the same minute. The times are
scheduled ones: live delays are not applied to either racer. Walking is estimated from
straight-line distance, so a race asks no outside routing service anything.
"""

from __future__ import annotations

import base64
import datetime as dt
import json

import streamlit as st
import trip_planner as tp
from data_processor import esc
from ui_components import day_timetable, israel_now, israel_today, page_intro

from modes import route_planner as rp

QUERY_KEY = "race"
SIG_KEY = "race_sig"  # the choices the visitor pressed Race on
APPLIED_KEY = "race_qp_applied"
SIDES = ("a", "b")


# ---------------------------------------------------------------------------
# Judging (pure)
# ---------------------------------------------------------------------------


def best_option(options: list[tp.Option]) -> tp.Option | None:
    """Earliest arrival, then the shorter trip, then fewer changes."""
    return min(options, key=lambda o: (o.arrive_min, o.travel_min, o.transfers), default=None)


def judge(first: tp.Option | None, second: tp.Option | None) -> tuple[int | str | None, int | None]:
    """(winner, margin in minutes): winner is 1, 2, "tie" or None when neither has a ride.

    A racer with a ride beats one without; there is no margin then."""
    if first is not None and second is not None:
        margin = abs(first.arrive_min - second.arrive_min)
        if not margin:
            return "tie", 0
        return (1 if first.arrive_min < second.arrive_min else 2), margin
    if first is not None:
        return 1, None
    if second is not None:
        return 2, None
    return None, None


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


# ---------------------------------------------------------------------------
# Share links
# ---------------------------------------------------------------------------


def encode_race(places: list[tp.Place], leave_at: str | None) -> str:
    """The four stops (coarsened like the planner's links) and the leave time, if fixed."""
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
    }
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_race(text: str) -> tuple[list[tp.Place], dt.time | None] | None:
    """Read a ?race= link; None for anything malformed or outside Israel."""
    try:
        data = json.loads(base64.urlsafe_b64decode(text.encode("ascii")).decode("utf-8"))
        places = data["p"]
        if len(places) != 4 or not all(rp._valid_place(p) and "lat" in p for p in places):
            return None
        leave_at = None if data.get("t") is None else dt.time.fromisoformat(data["t"])
        return [
            tp.Place(str(p.get("label", "")), float(p["lat"]), float(p["lon"])) for p in places
        ], leave_at
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _picker_key(number: int, side: str) -> str:
    return f"race{number}{side}"


def _restore() -> bool:
    """Put a shared race into the widgets (before they are drawn). True when one was applied."""
    shared = st.query_params.get(QUERY_KEY)
    if not shared or shared == st.session_state.get(APPLIED_KEY):
        return False
    race = decode_race(shared)
    if race is None:
        return False
    places, leave_at = race
    keys = [_picker_key(n, side) for n in (1, 2) for side in SIDES]
    for key, place in zip(keys, places, strict=True):
        st.session_state[f"{key}_q"] = place
    st.session_state["race_when"] = "Now" if leave_at is None else "Leave at"
    if leave_at is not None:
        st.session_state["race_time"] = leave_at
    st.session_state[APPLIED_KEY] = shared
    return True


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def render() -> None:
    restored = _restore()
    page_intro("Race", "Two trips, one winner: who gets there first by today's timetable?")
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
    depart_min, leave_at = now.hour * 60 + now.minute, None
    if when == "Leave at":
        picked = st.time_input("Time", value=now.floor("15min").time(), key="race_time", step=900)
        depart_min, leave_at = picked.hour * 60 + picked.minute, f"{picked:%H:%M}"

    ready = all(p is not None for p in ends)
    same = ready and any(ends[i].label == ends[i + 1].label for i in (0, 2))
    if same:
        st.warning("Each racer needs a different start and destination.")
    signature = encode_race(ends, leave_at) if ready and not same else None
    pressed = st.button(
        "Race", icon=":material/sports_score:", type="primary", key="race_go",
        disabled=signature is None,
    )
    if signature and (pressed or restored):
        st.session_state[SIG_KEY] = signature
    if signature is None or st.session_state.get(SIG_KEY) != signature:
        return
    st.query_params[QUERY_KEY] = signature
    st.session_state[APPLIED_KEY] = signature

    best = [
        best_option(
            rp._options(today, table.version, ends[i], ends[i + 1], depart_min, streets=False)
        )
        for i in (0, 2)
    ]
    winner, _margin = judge(*best)
    (st.success if winner is not None else st.info)(
        f"**{banner_text(*best)}**", icon=":material/sports_score:"
    )
    st.caption(
        f"Scheduled timetable times, both leaving at {tp.clock(depart_min)}. Live delays are "
        "not included. Walking is estimated from straight-line distance."
    )
    for number, column in zip((1, 2), st.columns(2, gap="medium"), strict=True):
        with column.container(border=True):
            origin, destination = ends[2 * number - 2], ends[2 * number - 1]
            _card(table, stops, number, origin, destination, best[number - 1], depart_min)
    with st.expander("Share this race", expanded=False):
        st.code(f"https://bus.ziondata.link/race?{QUERY_KEY}={signature}", language=None)


def _card(table, stops, number: int, origin: tp.Place, destination: tp.Place,
          option: tp.Option | None, depart_min: int) -> None:
    st.markdown(f"**Racer {number}** · {esc(origin.label)} → {esc(destination.label)}")
    st.badge("Scheduled", icon=":material/schedule:", color="gray")
    if option is None:
        st.markdown(f"No ride found leaving in the next {tp.WAIT_MAX_MIN} minutes.")
        return
    st.metric(
        "Arrives",
        tp.clock(option.arrive_min),
        help="Scheduled arrival at the destination, the last walk included.",
    )
    st.markdown(
        f"{option.arrive_min - depart_min} min from the start: leave "
        f"**{tp.clock(option.leave_min)}**, {option.travel_min} min on the way, "
        f"{option.transfers} change{'' if option.transfers == 1 else 's'}."
    )
    for leg in option.legs:
        st.markdown(
            f"- **{esc(rp._ride(table, leg.route))}** {tp.clock(leg.board_min)} "
            f"{esc(rp._stop_name(stops, leg.board_stop))} → {tp.clock(leg.alight_min)} "
            f"{esc(rp._stop_name(stops, leg.alight_stop))}"
        )
