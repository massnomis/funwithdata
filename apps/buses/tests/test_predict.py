import pandas as pd
from data_processor import live_ride_ids, nearby_departures_board
from predict import build_schedules, predict

NOW = pd.Timestamp("2026-12-23T08:10:00Z")


def _stop(ride, seq, dist, minute, **extra):
    at = pd.Timestamp("2026-12-23T08:00:00Z") + pd.Timedelta(minutes=minute)
    return {
        "gtfs_ride_id": ride,
        "stop_sequence": seq,
        "shape_dist_traveled": dist,
        "arrival_time": at.isoformat(),
        **extra,
    }


def _schedule():
    # A stop every kilometre, three minutes apart; the first has no distance, as in the API.
    rows = [_stop(7, i + 1, None if i == 0 else i * 1000, i * 3) for i in range(8)]
    return build_schedules(rows)[7]


def test_a_slow_trip_is_expected_later_than_one_on_time():
    on_time = predict(_schedule(), 2000, NOW - pd.Timedelta(minutes=4), 5000, NOW)
    slow = predict(_schedule(), 2000, NOW, 5000, NOW)  # ten minutes for a six minute stretch
    assert (slow.arrival - NOW) > (on_time.arrival - (NOW - pd.Timedelta(minutes=4)))
    # Nine timetabled minutes to go take longer than nine minutes.
    assert slow.arrival > NOW + pd.Timedelta(minutes=9)


def test_position_moves_forward_with_the_age_of_the_report():
    fresh = predict(_schedule(), 2000, NOW, 5000, NOW)
    old = predict(_schedule(), 2000, NOW - pd.Timedelta(minutes=2), 5000, NOW)
    assert fresh.position_m == 2000
    assert 2000 < old.position_m < 3000


def test_says_nothing_when_it_cannot_know():
    s = _schedule()
    assert predict(s, 0, NOW, 5000, NOW) is None  # may not have left
    assert predict(s, 6000, NOW, 5000, NOW) is None  # already past
    assert predict(s, 2000, NOW, float("nan"), NOW) is None
    assert predict(s, 2000, NOW, 9000, NOW) is None  # beyond the route
    assert build_schedules([_stop(1, 1, None, 0)]) == {}


def test_board_shows_expected_time_for_live_buses_only():
    def row(route_type):
        return _stop(
            7,
            6,
            5000,
            15,
            gtfs_ride__journey_ref="111_231226",
            gtfs_stop__lat=32.0,
            gtfs_stop__lon=34.8,
            gtfs_stop_id=1,
            gtfs_stop__name="x",
            gtfs_route__route_long_name="a-b<->c-d-1#",
            gtfs_route__operator_ref=3,
            gtfs_route__agency_name="x",
            gtfs_route__route_short_name="5",
            gtfs_route__route_mkt="1",
            gtfs_route__route_direction="1",
            gtfs_route__route_type=route_type,
        )

    pings = pd.DataFrame(
        {
            "siri_ride__journey_ref": ["2026-12-23-111"],
            "recorded_at_time": [NOW - pd.Timedelta(minutes=1)],
            "distance_from_journey_start": [2000],
        }
    )
    schedules = {7: _schedule()}
    assert live_ride_ids([row("3")], pings) == (7,)
    bus = nearby_departures_board([row("3")], (32.0, 34.8), NOW, pings, schedules=schedules)
    assert bus["expected_min"].iloc[0] > 5  # due in 5 by the timetable
    assert bus["expected_range"].iloc[0].endswith(" min")
    assert bus["next_min"].iloc[0] == 5
    for board in (
        nearby_departures_board([row("2")], (32.0, 34.8), NOW, pings, schedules=schedules),
        nearby_departures_board([row("3")], (32.0, 34.8), NOW, pings),
    ):
        assert board["expected"].iloc[0] == ""
        assert board["expected_range"].iloc[0] == ""



def test_eta_range_is_the_median_miss_either_side_and_never_before_now():
    from predict import MEDIAN_MISS_MIN, eta_range_min

    lo, hi = eta_range_min(10.0)
    assert (lo, hi) == (10.0 - MEDIAN_MISS_MIN, 10.0 + MEDIAN_MISS_MIN)
    assert eta_range_min(1.0)[0] == 0.0
