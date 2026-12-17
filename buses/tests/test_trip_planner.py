import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gtfs_timetable import DayTimetable  # noqa: E402
from trip_planner import (  # noqa: E402
    Place,
    build_index,
    bus_delays,
    clock,
    leg_delay,
    leg_path,
    live_arrival,
    plan_trips,
    search_places,
    stops_near,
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
        o
        for o in plan_trips(t, t.stops, index, place(0), place(2), 590)
        if o.transfers == 1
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
