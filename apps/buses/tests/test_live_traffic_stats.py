"""Trend figures on the live map: a handful of buses must not read as a city-wide trend."""

import math

import pandas as pd
import pytest
from data_processor import fleet_word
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


def test_fleet_word_names_rail_among_the_live_vehicles():
    mixed = pd.DataFrame({"service": ["Bus", "Light rail"]})
    assert fleet_word(mixed, 2) == "vehicles"
    assert fleet_word(mixed, 1) == "vehicle"
    buses_only = pd.DataFrame({"service": ["Bus", "On-demand bus"]})
    assert fleet_word(buses_only, 2) == "buses"
    assert fleet_word(buses_only, 1) == "bus"


@pytest.mark.parametrize("rail", ["Israel Railways", "Kfir"])
def test_fleet_word_counts_rail_operators_as_mixed_even_when_labelled_bus(rail):
    live = pd.DataFrame({"service": ["Bus", "Bus"], "operator": ["Egged", rail]})
    assert fleet_word(live, 2) == "vehicles"
    assert fleet_word(live, 1) == "vehicle"


def test_freshness_line_shows_position_age_and_cadence():
    fetched = pd.Timestamp("2026-12-24 21:21:05", tz="Asia/Jerusalem")
    newest = pd.Timestamp("2026-12-24 19:03:12", tz="UTC")  # 21:03:12 Israel
    line = live_traffic.freshness_line(fetched, newest, 10, paused=False)
    assert "Positions reported up to 21:03:12 Israel time (17 min ago)" in line
    # The measured age is stated; the feed is not claimed to run late normally.
    assert "15–20" not in line and "normally" not in line
    assert "checked 21:21:05" in line
    assert "updates automatically every 15 seconds" in line


def test_freshness_line_paused_and_fresh():
    fetched = pd.Timestamp("2026-12-24 21:21:05", tz="Asia/Jerusalem")
    newest = pd.Timestamp("2026-12-24 19:20:40", tz="UTC")  # 25 s old
    line = live_traffic.freshness_line(fetched, newest, 5, paused=True)
    assert "(25 s ago)" in line
    assert "15–20" not in line and "normally" not in line
    assert line.endswith("auto-updates paused")


def test_pin_alpha_fades_with_report_age_only():
    # Fainter = older report: full strength when fresh, strictly
    # fainter as the report ages, faint floor for the stale tail.
    assert live_traffic.age_alpha(0) == 255
    assert live_traffic.age_alpha(120) == 255
    ages = [120, 240, 300, 480, 600, 3600]
    alphas = [live_traffic.age_alpha(a) for a in ages]
    assert alphas == sorted(alphas, reverse=True)
    assert alphas[2] < 200  # about half by the active limit
    assert alphas[-1] < 64  # faint floor, never invisible
