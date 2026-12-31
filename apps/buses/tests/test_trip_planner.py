import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gtfs_timetable import DayTimetable  # noqa: E402
from trip_planner import (  # noqa: E402
    LegBasis,
    Place,
    WalkLeg,
    build_index,
    build_itinerary,
    bus_delays,
    clock,
    confidence_score,
    dashed,
    describe_place,
    estimate_walk,
    leg_delay,
    leg_path,
    leg_segments,
    live_arrival,
    plan_trips,
    search_places,
    sort_itineraries,
    stops_near,
    street_walk,
    trip_delay,
    walk_min_exact,
)

# Stops (lat, lon): 0 = A, 1 and 3 a change ~60 m apart, 2 = B, 4 far away. 0.001° ≈ 100 m.
STOPS = [
    (32.000, 34.000),
    (32.000, 34.050),
    (32.000, 34.100),
    (32.0005, 34.0505),
    (32.300, 34.300),
]
# Trips as (route, [(stop, minute), ...]): the change A→1 / 3→B, a slow direct, and one that
# leaves A before you could reach it.
TRIPS = [
    (0, [(0, 600), (1, 610)]),
    (1, [(3, 618), (2, 628)]),
    (2, [(0, 605), (4, 630), (2, 660)]),
    (1, [(3, 700), (2, 710)]),
]


def make_table() -> DayTimetable:
    inst, stop, minute = [], [], []
    for i, (_, visits) in enumerate(TRIPS):
        for s, m in visits:
            inst.append(i)
            stop.append(s)
            minute.append(m)
    n = len(inst)
    stops = pd.DataFrame(
        {
            "stop_id": range(len(STOPS)),
            "code": [str(100 + i) for i in range(len(STOPS))],
            "name": [f"עצירה {i}" for i in range(len(STOPS))],
            "city": "עיר",
            "lat": [p[0] for p in STOPS],
            "lon": [p[1] for p in STOPS],
            "name_en": [f"Stop {i}" for i in range(len(STOPS))],
            "city_en": "Town",
        }
    )
    routes = pd.DataFrame(
        {"route_id": [10, 11, 12], "route_short_name": ["1", "2", "3"], "line_key": ["a", "b", "c"]}
    )
    return DayTimetable(
        day="2026-12-17",
        version="t",
        inst=np.array(inst, dtype=np.int32),
        stop=np.array(stop, dtype=np.int32),
        minute=np.array(minute, dtype=np.int16),
        pair=np.full(n, -1, dtype=np.int32),
        inst_route=np.array([t[0] for t in TRIPS], dtype=np.int32),
        routes=routes,
        stops=stops,
        pair_a=np.zeros(0, dtype=np.int32),
        pair_b=np.zeros(0, dtype=np.int32),
        pair_offsets=np.zeros(1, dtype=np.int64),
        pair_coords=np.zeros((0, 2), dtype=np.float32),
    )


def place(i: int) -> Place:
    return Place(f"Stop {i}", *STOPS[i])


def test_walk_and_clock():
    assert walk_min_exact(0) == 0
    assert walk_min_exact(0.3) == 5
    assert clock(605) == "10:05" and clock(1440 + 5) == "00:05"


def test_stops_near_skips_unserved_and_far():
    t = make_table()
    near = stops_near(t.stops, *STOPS[1], max_km=0.2)
    assert set(near["stop"]) == {1, 3}
    only = stops_near(t.stops, *STOPS[1], max_km=0.2, served=np.array([1, 1, 1, 0, 1], bool))
    assert list(only["stop"]) == [1]


def test_search_places_by_name_town_code_and_hebrew():
    stops = make_table().stops
    assert search_places(stops, "s")[:0] == []  # too short
    assert search_places(stops, "Stop 2")[0].label == "Stop 2, Town"
    assert search_places(stops, "עצירה 3")[0].label == "Stop 3, Town"
    assert search_places(stops, "103")[0].label.startswith("Stop 103")
    assert search_places(stops, "town")[0].label == "Town (town centre)"
    assert search_places(stops, "zzzz") == []


def test_plan_finds_the_change_and_not_the_missed_bus():
    t = make_table()
    options = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)
    shapes = {(o.transfers, tuple(leg.route for leg in o.legs)) for o in options}
    assert (1, (0, 1)) in shapes  # 1 then 2, changing at the stops 60 m apart
    assert (0, (2,)) in shapes  # the slow direct bus
    best = options[0]
    assert best.transfers == 1 and best.arrive_min == 628
    assert best.legs[0].board_min == 600 and best.legs[1].board_min == 618
    assert best.walk_change_km < 0.1
    # Nothing leaves later than the 90-minute wait allows, and the 12:00 bus isn't offered.
    assert all(o.legs[0].board_min <= 590 + 90 for o in options)


def test_plan_after_the_bus_leaves_uses_the_next_one_or_none():
    t = make_table()
    # Ready at 601: the 10:00 bus has gone, so the change isn't possible; only the direct bus is.
    options = plan_trips(t, t.stops, build_index(t), place(0), place(2), 601)
    assert [o.transfers for o in options] == [0]
    assert plan_trips(t, t.stops, build_index(t), place(2), place(0), 590) == []


def test_leg_path_straight_when_no_street_shape():
    t = make_table()
    opt = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)[0]
    path = leg_path(t, t.stops, opt.legs[0])
    assert path[0] == [34.0, 32.0] and path[-1] == [34.05, 32.0]
    # ...but it is labelled geometry missing, for dashed schematic drawing.
    segments = leg_segments(t, t.stops, opt.legs[0])
    assert [g for _p, g in segments] == ["missing"]


def test_leg_segments_gtfs_shape_and_pair_geometry_inference():
    # A store whose one stretch was cut from a GTFS shape (curved, ends on
    # the shape) and whose other is the straight stop ends: the shaped flag
    # is inferred conservatively for pre-schema-6 stores.
    base = make_table()
    coords = np.array(
        [[34.0, 32.0], [34.02, 32.01], [34.05, 32.0],   # curved: gtfs_shape
         [34.05, 32.0], [34.10, 32.0]],                   # stop ends: missing
        dtype=np.float32,
    )
    t = DayTimetable(
        **{**base.__dict__,
           "pair": np.array([0, -1, 1, -1, -1, -1, -1, -1], dtype=np.int32),
           "pair_a": np.array([0, 1], dtype=np.int32),
           "pair_b": np.array([1, 2], dtype=np.int32),
           "pair_offsets": np.array([0, 3, 5], dtype=np.int64),
           "pair_coords": coords,
           "pair_shaped": None}
    )
    assert t.pair_geometry(0) == "gtfs_shape"
    assert t.pair_geometry(1) == "missing"
    opt = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)[0]
    segments = leg_segments(t, t.stops, opt.legs[0])
    assert [g for _p, g in segments] == ["gtfs_shape"]
    assert len(segments[0][0]) == 3


def test_trip_delay_reads_between_the_nearest_stops():
    lat = np.array([32.0, 32.0, 32.0])
    lon = np.array([34.00, 34.05, 34.10])
    sched = np.array([600.0, 610.0, 620.0])
    # Half way between stops 0 and 1 at 10:08: schedule says 10:05, so 3 minutes late.
    assert round(trip_delay(lat, lon, sched, 32.0, 34.025, 608.0), 1) == 3.0
    assert trip_delay(lat, lon, sched, 32.0, 34.05, 609.0) == -1.0  # at a stop, early
    assert trip_delay(lat, lon, sched, 32.5, 34.05, 609.0) is None  # off its route


def test_bus_delays_matches_trips_by_start_time_and_leg_delay():
    t = make_table()
    index = build_index(t)
    # Route 0's only trip starts 10:00 Israel time (08:00 UTC in December), and the bus
    # reports at 10:08 half way along: 3 min late.
    pings = pd.DataFrame(
        {
            "vehicle": ["v1", "v2"],
            "lat": [32.0, 32.0],
            "lon": [34.025, 34.025],
            "recorded_at_time": pd.to_datetime(["2026-12-17T08:08:00Z"] * 2),
            "siri_ride__scheduled_start_time": [
                "2026-12-17T08:00:00+00:00",
                "2026-12-17T08:07:00+00:00",  # no such trip: left out
            ],
        }
    )
    buses = bus_delays(t, index, 0, pings, "Asia/Jerusalem")
    assert list(buses["vehicle"]) == ["v1"] and round(buses["delay_min"].iloc[0], 1) == 3.0
    plan = plan_trips(t, t.stops, index, place(0), place(2), 590)
    leg = next(o for o in plan if o.transfers == 1).legs[0]
    assert leg_delay(leg, buses) == (buses["delay_min"].iloc[0], "this bus")
    other = leg.__class__(**{**leg.__dict__, "trip": 99})
    assert leg_delay(other, buses)[1] == "buses on this line"
    assert leg_delay(leg, buses.iloc[0:0]) == (0.0, "timetable only")


def test_live_arrival_adds_delay_and_catches_the_next_bus_when_the_change_is_missed():
    t = make_table()
    index = build_index(t)
    option = next(
        o for o in plan_trips(t, t.stops, index, place(0), place(2), 590) if o.transfers == 1
    )
    on_time = live_arrival(t, index, option, [(0.0, "x"), (0.0, "x")], t.stops)
    assert on_time.arrive_min == option.arrive_min and on_time.delta_min == 0

    # 4 min late on the first ride: in at 10:14, the second bus leaves 10:18: still caught
    # (walk 1 min + 2 min to spare), and the delay carries over only for the first leg.
    late = live_arrival(t, index, option, [(4.0, "this bus"), (0.0, "x")], t.stops)
    assert late.arrive_min == 628 and not late.legs[1].missed

    # 10 min late: in at 10:20, too late for 10:18, so the next trip of that line (11:40).
    missed = live_arrival(t, index, option, [(10.0, "this bus"), (0.0, "x")], t.stops)
    assert missed.legs[1].missed and missed.arrive_min == 710
    assert missed.delta_min == 82
    # Early buses count as on time.
    assert live_arrival(t, index, option, [(-5.0, "x"), (0.0, "x")], t.stops).delta_min == 0


# ---------------------------------------------------------------------------
# Walking legs, confidence, sorting
# ---------------------------------------------------------------------------


def fake_fetch_factory(calls):
    def fetch(lat1, lon1, lat2, lon2):
        calls.append((lat1, lon1, lat2, lon2))
        # A walk 1.2× the straight line, bending through a mid point.
        crow = estimate_walk(lat1, lon1, lat2, lon2).km / 1.3
        return crow * 1200, [[lon1, lat1], [(lon1 + lon2) / 2, lat1], [lon2, lat2]]

    return fetch


def test_estimate_walk_is_labelled_and_uses_the_factor():
    w = estimate_walk(32.0, 34.0, 32.0, 34.0036)  # ≈ 340 m crow-flies
    assert w.is_estimate and "estimate" in w.label
    assert abs(w.km - 0.34 * 1.3) < 0.02 and w.minutes == walk_min_exact(0.34)


def test_street_walk_uses_the_router_then_falls_back_labelled():
    calls = []
    w = street_walk(32.1, 34.1, 32.1, 34.1036, fetch=fake_fetch_factory(calls))
    assert w.source == "street" and w.label == "street route" and len(w.path) == 3
    assert abs(w.km - 0.34 * 1.2) < 0.03 and w.minutes == int(-(-w.km // (5 / 60)))
    street_walk(32.1, 34.1, 32.1, 34.1036, fetch=fake_fetch_factory(calls))
    assert len(calls) == 1  # the second ask is served from the cache

    def down(*_):
        raise OSError("no network")

    f = street_walk(32.2, 34.2, 32.2, 34.2036, fetch=down)
    assert f.is_estimate and f.km > 0
    assert street_walk(32.3, 34.3, 32.3, 34.3036, fetch=down, use_streets=False).is_estimate
    # A route twice as long as the estimate is nonsense, not a walk.
    silly = street_walk(
        32.4, 34.4, 32.4, 34.4036, fetch=lambda *_: (9000.0, [[34.4, 32.4], [34.4, 32.5]])
    )
    assert silly.is_estimate
    # Under 20 m there is nothing to look up.
    boom = street_walk(32.5, 34.5, 32.5, 34.50005, fetch=lambda *_: 1 / 0)
    assert boom.source == "adjacent" and not boom.is_estimate and boom.minutes <= 1


def test_dashed_cuts_a_path_into_short_pieces():
    d = dashed([(34.0, 32.0), (34.0036, 32.0)], dash_m=20, gap_m=20)  # ≈ 340 m
    assert 7 <= len(d) <= 10 and all(len(x) >= 2 for x in d)
    assert dashed([(34.0, 32.0)]) == []


def test_confidence_levels_and_reasons():
    live = LegBasis("this bus", 1.0)
    high = confidence_score([live], [])
    assert high.score == 100 and high.level == "High"
    assert confidence_score([LegBasis("buses on this line", 2)], []).score == 90
    table_only = confidence_score([LegBasis()], [])
    assert table_only.score == 75 and table_only.level == "High"  # on the line: -25 → exactly 75
    two = confidence_score([LegBasis(), LegBasis()], [12], walk_estimated=True)
    assert two.score == 45 and two.level == "Low"
    tight = confidence_score([live, live], [1])
    assert (
        tight.score == 65
        and tight.level == "Medium"
        and any("likely missed" in r for r in tight.reasons)
    )
    assert confidence_score([LegBasis("this bus", 20)], []).score == 85
    assert confidence_score([live], [], catchable=False).score == 70
    assert confidence_score([LegBasis()] * 2, [0, 0]).score == 0  # never below zero


def test_itinerary_totals_include_street_walks_and_change_slack():
    t = make_table()
    opt = [
        o for o in plan_trips(t, t.stops, build_index(t), place(0), place(2), 590) if o.transfers
    ][0]
    walker = lambda a, b, c, d: street_walk(a, b, c, d, use_streets=False)  # noqa: E731
    it = build_itinerary(t.stops, opt, place(0), place(2), 590, walker)
    assert it.arrive_min == opt.legs[-1].alight_min + it.end_walk.minutes
    assert it.leave_min == opt.legs[0].board_min - it.start_walk.minutes
    assert it.travel_min == it.arrive_min - it.leave_min
    assert len(it.walks) == 3 and len(it.change_walks) == 1 and it.walk_estimated
    assert it.walk_min == sum(w.minutes for w in it.walks)
    assert it.signature  # same trip, same signature
    # A 60-minute street walk at the start can't be caught from 590: flagged.
    long_walk = lambda *a: WalkLeg(5.0, 60, ((34.0, 32.0), (34.05, 32.0)), "street")  # noqa: E731
    late = build_itinerary(t.stops, opt, place(0), place(2), 590, long_walk)
    assert any("longer than the time before the vehicle" in r for r in late.confidence.reasons)


def test_sort_modes_rerank():
    t = make_table()
    options = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)
    walker = lambda a, b, c, d: street_walk(a, b, c, d, use_streets=False)  # noqa: E731
    its = [
        build_itinerary(
            t.stops,
            o,
            place(0),
            place(2),
            590,
            walker,
            [LegBasis("this bus", 1) if o.transfers else LegBasis() for _ in o.legs],
        )
        for o in options
    ]
    assert len(its) >= 2
    fastest = sort_itineraries(its, "fastest")
    assert [i.arrive_min for i in fastest] == sorted(i.arrive_min for i in its)
    fewest = sort_itineraries(its, "transfers")
    assert fewest[0].transfers == min(i.transfers for i in its)
    sure = sort_itineraries(its, "confidence")
    assert sure[0].confidence.score == max(i.confidence.score for i in its)
    assert [i.signature for i in sort_itineraries(its, "nonsense")] == [
        i.signature for i in sort_itineraries(its, "best")
    ]
    # The sort modes give different first places here: the change is fastest, the direct bus has fewer changes.
    assert fastest[0].transfers == 1 and fewest[0].transfers == 0


def test_describe_place_names_the_nearest_stop():
    stops = make_table().stops
    assert describe_place(stops, 32.0002, 34.0).startswith("near Stop 0, Town (")
    assert describe_place(stops, 33.0, 35.0) == "no stop within 700 m"


def test_live_arrival_takes_street_walk_minutes():
    t = make_table()
    opt = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)[0]
    idx = build_index(t)
    base = live_arrival(t, idx, opt, [(0.0, "timetable only")] * len(opt.legs), t.stops)
    longer = live_arrival(
        t,
        idx,
        opt,
        [(0.0, "timetable only")] * len(opt.legs),
        t.stops,
        walk_end_min=base.arrive_min - opt.legs[-1].alight_min + 7,
    )
    assert longer.arrive_min == base.arrive_min + 7


def test_plan_two_changes_uses_three_rides_and_keeps_change_slack():
    stops_xy = [
        (32.0000, 34.0000),
        (32.0000, 34.0100),
        (32.0005, 34.0105),  # ~70 m from stop 1: first change
        (32.0010, 34.0200),
        (32.0015, 34.0205),  # ~70 m from stop 3: second change
        (32.0020, 34.0300),  # B
    ]
    trips = [
        (0, [(0, 600), (1, 610)]),
        (1, [(2, 614), (3, 622)]),
        (2, [(4, 626), (5, 638)]),
    ]
    inst, stop, minute = [], [], []
    for i, (_, visits) in enumerate(trips):
        for s, m in visits:
            inst.append(i)
            stop.append(s)
            minute.append(m)
    stops = pd.DataFrame(
        {
            "stop_id": range(len(stops_xy)),
            "code": [str(200 + i) for i in range(len(stops_xy))],
            "name": [f"עצירה {i}" for i in range(len(stops_xy))],
            "city": "עיר",
            "lat": [p[0] for p in stops_xy],
            "lon": [p[1] for p in stops_xy],
            "name_en": [f"Stop {i}" for i in range(len(stops_xy))],
            "city_en": "Town",
        }
    )
    routes = pd.DataFrame(
        {"route_id": [20, 21, 22], "route_short_name": ["4", "5", "6"], "line_key": ["x", "y", "z"]}
    )
    t = DayTimetable(
        day="2026-12-17",
        version="t",
        inst=np.array(inst, dtype=np.int32),
        stop=np.array(stop, dtype=np.int32),
        minute=np.array(minute, dtype=np.int16),
        pair=np.full(len(inst), -1, dtype=np.int32),
        inst_route=np.array([tr[0] for tr in trips], dtype=np.int32),
        routes=routes,
        stops=stops,
        pair_a=np.zeros(0, dtype=np.int32),
        pair_b=np.zeros(0, dtype=np.int32),
        pair_offsets=np.zeros(1, dtype=np.int64),
        pair_coords=np.zeros((0, 2), dtype=np.float32),
    )
    a = Place("A", *stops_xy[0])
    b = Place("B", *stops_xy[5])
    opts = plan_trips(t, stops, build_index(t), a, b, 590, max_changes=2)
    hops = [o for o in opts if o.transfers == 2]
    assert hops, opts
    best = hops[0]
    assert [lg.route for lg in best.legs] == [0, 1, 2]
    assert best.arrive_min == 638
    for prev, nxt in zip(best.legs, best.legs[1:], strict=False):
        assert nxt.board_min >= prev.alight_min + 2  # change slack kept


def test_active_steps_direct_and_change():
    from functools import partial

    from trip_planner import active_steps, ride_progress, scheduled_step_index

    table = make_table()
    walker = partial(street_walk, use_streets=False)
    options = plan_trips(table, table.stops, build_index(table), place(0), place(2), 590)
    change = [o for o in options if o.transfers][0]
    it = build_itinerary(table.stops, change, place(0), place(2), 590, walker)
    steps = active_steps(
        it, "A", "B",
        lambda s: f"Stop {s}", lambda r: f"Line {r + 1}",
        lambda w: f"{w.km:.1f} km · {w.minutes} min",
    )
    assert [s.kind for s in steps] == [
        "walk", "wait", "ride", "walk", "wait", "ride", "walk", "arrive",
    ]
    assert steps[1].advance_label == "I'm on the bus"
    assert steps[2].advance_label == "I got off"
    assert "Leave by" in steps[0].detail
    assert scheduled_step_index(steps, steps[0].start_min - 5) == 0
    assert scheduled_step_index(steps, steps[-1].start_min + 5) == len(steps) - 1
    # ride progress: board 600, stops 605, alight 610
    assert ride_progress([600, 605, 610], 600) == (2, 1)
    assert ride_progress([600, 605, 610], 606) == (1, 2)
    assert ride_progress([600, 605, 610], 610) == (0, 2)
