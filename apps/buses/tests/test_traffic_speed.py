"""Traffic-speed prototype: grid of median bus speeds and route congestion factor."""

import pandas as pd
import pytest
import traffic_speed as ts


def _buses(rows):
    return pd.DataFrame(rows, columns=["lat", "lon", "velocity"])


def test_speed_grid_needs_enough_moving_buses():
    buses = _buses(
        [
            (32.080, 34.780, 20),
            (32.0801, 34.7801, 25),
            (32.0802, 34.7802, 30),
            (32.090, 34.790, 40),  # other cell, too few
            (32.080, 34.780, 1),  # stopped: ignored
        ]
    )
    grid = ts.speed_grid(buses, cell_m=300, min_buses=3)
    assert len(grid) == 1
    assert grid["n"].iat[0] == 3
    assert grid["kmh"].iat[0] == pytest.approx(25, abs=1)


def test_speed_colours_slow_red_fast_green_solid():
    assert ts.speed_colour(40) == [15, 122, 69, 255]  # fast = green, solid
    assert ts.speed_colour(10) == [214, 59, 59, 255]  # slow = red, solid
    assert ts.speed_colour(15)[3] == 255


def test_route_congestion_when_buses_slower_than_timetable():
    pings = pd.DataFrame(
        {
            "vehicle": ["a", "b", "c"],
            "velocity": [10.0, 12.0, 30.0],
            "recorded_at_time": pd.date_range("2026-12-17", periods=3, freq="1min", tz="UTC"),
        }
    )
    factor, observed, n = ts.route_congestion(pings, scheduled_kmh=25.0)
    assert n == 3 and observed == pytest.approx(12.0)
    assert factor == pytest.approx(min(ts.MAX_CONGESTION_FACTOR, 25 / 12))


def test_route_congestion_none_when_too_few_buses():
    pings = pd.DataFrame(
        {
            "vehicle": ["a"],
            "velocity": [10.0],
            "recorded_at_time": pd.Timestamp("2026-12-17", tz="UTC"),
        }
    )
    assert ts.route_congestion(pings, 25.0) is None
