"""Trend figures on the live map: a handful of buses must not read as a city-wide trend."""

import math

import pandas as pd
from modes import live_traffic


def _buses(speeds):
    return pd.DataFrame({"velocity": speeds})


def test_share_and_median_over_moving_buses():
    share, typical = live_traffic.trend_figures(_buses([0, 0, 20, 30]))
    assert share == 0.5
    assert typical == 25.0


def test_empty_frame_gives_nan_not_an_error():
    share, typical = live_traffic.trend_figures(_buses([]))
    assert math.isnan(share) and math.isnan(typical)


def test_nobody_moving_has_no_typical_speed():
    share, typical = live_traffic.trend_figures(_buses([0, 1]))
    assert share == 0.0
    assert math.isnan(typical)


def test_minimum_sample_is_stated():
    assert live_traffic.MIN_TREND_BUSES >= 5
