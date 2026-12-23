import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transfer import (  # noqa: E402
    MIN_CHANGE_MIN,
    chain_connection,
    meeting_points,
    visits_frame,
    walk_minutes,
)

# 0.001° of latitude is about 111 m.


def _stops(points, ids=None, codes=None):
    return [
        {
            "seq": k + 1,
            "name": f"S{k + 1}",
            "coordinates": [lon, lat],
            "stop_id": None if ids is None else ids[k],
            "code": "" if codes is None else codes[k],
        }
        for k, (lon, lat) in enumerate(points)
    ]


def test_walk_minutes():
    assert walk_minutes(0) == MIN_CHANGE_MIN
    assert walk_minutes(float("nan")) == MIN_CHANGE_MIN
    # 300 m crow flies -> 390 m on foot at 5 km/h -> 4.7 min -> 5
    assert walk_minutes(0.3) == 5


def test_meeting_at_a_shared_stop():
    a = _stops([(34.00, 32.0), (34.01, 32.0), (34.02, 32.0)], ids=[1, 2, 3])
    b = _stops([(34.01, 32.05), (34.01, 32.0), (34.01, 31.95)], ids=[9, 2, 8])
    pts = meeting_points(a, b)
    assert len(pts) == 1
    p = pts[0]
    assert (p["a_index"], p["b_index"], p["km"], p["same_stop"]) == (1, 1, 0.0, True)


def test_meeting_by_walking_and_too_far():
    a = _stops([(34.00, 32.0), (34.01, 32.0), (34.02, 32.0)])
    near = _stops([(34.01, 32.002), (34.01, 32.05)])  # ~220 m north of A's 2nd stop
    far = _stops([(34.01, 32.01), (34.01, 32.05)])  # ~1.1 km
    pts = meeting_points(a, near)
    assert len(pts) == 1 and pts[0]["a_index"] == 1 and not pts[0]["same_stop"]
    assert 0.2 < pts[0]["km"] < 0.25
    assert meeting_points(a, far) == []


def test_meeting_only_after_boarding_and_not_at_b_last_stop():
    a = _stops([(34.00, 32.0), (34.01, 32.0), (34.02, 32.0)], ids=[1, 2, 3])
    b = _stops([(34.00, 32.0), (34.00, 32.05)], ids=[1, 7])
    # B passes A's first stop, but you get on A there: nothing after it.
    assert meeting_points(a, b, after_a=0) == []
    # B ends at A's middle stop: you can't get on B at its last stop.
    b_end = _stops([(34.01, 32.05), (34.01, 32.0)], ids=[7, 2])
    assert meeting_points(a, b_end) == []


def test_shared_stretch_gives_one_point_with_the_shortest_walk():
    # A and B run side by side for three stops, B 150, 50 then 250 m away.
    a = _stops([(34.00, 32.0), (34.01, 32.0), (34.02, 32.0), (34.03, 32.0), (34.04, 32.0)])
    b = _stops([(34.01, 32.00135), (34.02, 32.00045), (34.03, 32.00225), (34.03, 32.05)])
    pts = meeting_points(a, b)
    assert len(pts) == 1
    assert pts[0]["a_index"] == 2 and pts[0]["b_index"] == 1


def _visit(ride, route, stop, hhmm):
    return {
        "gtfs_ride_id": ride,
        "gtfs_ride__gtfs_route_id": route,
        "gtfs_stop_id": stop,
        "arrival_time": f"2026-12-13T{hhmm}:00+02:00",
    }


def test_chain_connection_two_legs():
    rows = [
        # Line A (route 10): ride 1 passes stop 100 at 10:00, stop 200 at 10:20; ride 2 an hour later.
        _visit(1, 10, 100, "10:00"),
        _visit(1, 10, 200, "10:20"),
        _visit(2, 10, 100, "11:00"),
        _visit(2, 10, 200, "11:20"),
        # Line B (route 20) at stop 300: 10:21 is too soon after a 5-minute walk, 10:30 works.
        _visit(5, 20, 300, "10:21"),
        _visit(6, 20, 300, "10:30"),
        # Another route at the same stop is ignored.
        _visit(9, 99, 300, "10:26"),
    ]
    legs = [
        {"route_id": 10, "board_stop_id": 100, "alight_stop_id": 200, "walk_min": 5},
        {"route_id": 20, "board_stop_id": 300, "alight_stop_id": None, "walk_min": 0},
    ]
    start = pd.Timestamp("2026-12-13T09:50:00+02:00").tz_convert("UTC")
    trip = chain_connection(visits_frame(rows), legs, start)
    assert len(trip) == 2
    assert trip[0]["board"] == pd.Timestamp("2026-12-13T08:00:00Z")
    assert trip[0]["alight"] == pd.Timestamp("2026-12-13T08:20:00Z")
    assert trip[0]["change_min"] is None
    assert trip[1]["board"] == pd.Timestamp("2026-12-13T08:30:00Z")
    assert trip[1]["alight"] is None
    assert trip[1]["change_min"] == 10


def test_chain_connection_skips_a_ride_that_has_left_and_stops_without_a_link():
    rows = [
        _visit(1, 10, 100, "10:00"),
        _visit(1, 10, 200, "10:20"),
        _visit(2, 10, 100, "11:00"),
        _visit(2, 10, 200, "11:20"),
    ]
    legs = [
        {"route_id": 10, "board_stop_id": 100, "alight_stop_id": 200, "walk_min": 3},
        {"route_id": 20, "board_stop_id": 300, "alight_stop_id": None, "walk_min": 0},
    ]
    start = pd.Timestamp("2026-12-13T10:05:00+02:00").tz_convert("UTC")
    trip = chain_connection(visits_frame(rows), legs, start)
    assert len(trip) == 1  # no line B in the data: the plan ends after the first leg
    assert trip[0]["board"] == pd.Timestamp("2026-12-13T09:00:00Z")


def test_visits_frame_empty():
    assert visits_frame([]).empty


def test_text_layers_pass_character_set_as_a_js_string():
    """pydeck evaluates string props as JavaScript, so character_set="auto" names a
    variable (a function, in the browser) and the TextLayer fails to start; the bus
    labels then never draw. It has to be the quoted string '"auto"'."""
    import re
    from pathlib import Path

    modes = Path(__file__).resolve().parents[1] / "modes"
    for path in modes.glob("*.py"):
        for value in re.findall(
            r"character_set\s*=\s*([^,\n)]+)", path.read_text(encoding="utf-8")
        ):
            assert value.strip() in {"'\"auto\"'", "\"'auto'\""}, (
                f"{path.name}: character_set={value}"
            )


def test_meeting_points_listed_in_route_order():
    # B touches A twice: at A's 2nd stop (200 m walk) and at A's 4th stop (same stop).
    a = _stops(
        [(34.00, 32.0), (34.01, 32.0), (34.02, 32.0), (34.03, 32.0), (34.04, 32.0)],
        ids=[1, 2, 3, 4, 5],
    )
    b = _stops([(34.01, 32.0018), (34.02, 32.02), (34.03, 32.0), (34.03, 31.95)], ids=[7, 8, 4, 9])
    pts = meeting_points(a, b)
    assert [p["a_index"] for p in pts] == [1, 3]
    assert pts[1]["same_stop"] and not pts[0]["same_stop"]


def test_later_line_choice_follows_the_line_before_it():
    from modes.transfer_planner import _default_pick

    state: dict = {}
    _default_pick(state, "p", ["tlv18", "haifa18"], {"route_id": 1})
    assert state["p"] == "tlv18"
    state["p"] = "haifa18"  # picked by hand: kept while line 1 stays the same
    _default_pick(state, "p", ["tlv18", "haifa18"], {"route_id": 1})
    assert state["p"] == "haifa18"
    # another line before it: start again from its best match
    _default_pick(state, "p", ["acre18", "tlv18"], {"route_id": 2})
    assert state["p"] == "acre18"


def test_first_line_choice_is_kept():
    from modes.transfer_planner import _default_pick

    state = {"p": "b"}
    _default_pick(state, "p", ["a", "b"], None)
    assert state["p"] == "b"


def test_change_choice_resets_when_the_boarding_stop_moves():
    from modes.transfer_planner import _change_key

    a, b = {"route_id": 5, "board": 0}, {"route_id": 18}
    first = _change_key(0, a, b)
    assert _change_key(0, {**a, "board": 12}, b) != first
    assert _change_key(0, dict(a), b) == first
