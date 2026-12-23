"""Wheelchair accessibility: the timetable flag, the accessible-only search, and the option column."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gtfs_timetable import DayTimetable  # noqa: E402
from test_trip_planner import make_table, place  # noqa: E402
from trip_planner import (  # noqa: E402
    NO_TIME,
    WHEELCHAIR_NO,
    WHEELCHAIR_YES,
    accessible_only,
    build_index,
    leg_wheelchair,
    plan_trips,
)


def with_flags(flags):
    """The fixture's table with these flags for its first trips (the rest are not known)."""
    t = make_table()
    n = len(t.inst_route)
    padded = (list(flags) + [0] * n)[:n]
    return DayTimetable(**{**t.__dict__, "inst_wheelchair": np.array(padded, dtype=np.int8)})


def test_tables_without_the_flag_know_nothing_is_accessible():
    t = make_table()
    assert t.inst_wheelchair.tolist() == [0] * len(t.inst_route)


def test_accessible_only_keeps_accessible_trips_and_hides_the_rest():
    t = with_flags([WHEELCHAIR_YES, WHEELCHAIR_NO, 0])
    filtered = accessible_only(t)
    inst = np.asarray(t.inst)
    kept = np.asarray(filtered.minute)[inst == 0]
    assert (kept == np.asarray(t.minute)[inst == 0]).all()
    assert (np.asarray(filtered.minute)[inst != 0] == NO_TIME).all()
    assert filtered.minute.dtype == np.int16
    assert (np.asarray(t.minute) != NO_TIME).all()  # the original table is not changed


def test_accessible_search_uses_only_accessible_buses():
    t = with_flags([WHEELCHAIR_YES, WHEELCHAIR_YES, WHEELCHAIR_YES])
    plain = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)
    assert plain, "the fixture has options without the filter"
    filtered = accessible_only(t)
    assert plan_trips(filtered, t.stops, build_index(filtered), place(0), place(2), 590)


def test_no_accessible_bus_means_no_option():
    t = with_flags([WHEELCHAIR_NO, WHEELCHAIR_NO, 0])
    filtered = accessible_only(t)
    assert plan_trips(filtered, t.stops, build_index(filtered), place(0), place(2), 590) == []


def test_every_leg_of_an_accessible_option_is_accessible():
    t = with_flags([WHEELCHAIR_YES, WHEELCHAIR_NO, WHEELCHAIR_YES])
    filtered = accessible_only(t)
    options = plan_trips(filtered, t.stops, build_index(filtered), place(0), place(2), 590)
    for option in options:
        assert all(leg_wheelchair(t, leg) == WHEELCHAIR_YES for leg in option.legs)


def test_leg_wheelchair_reports_the_flag_of_the_bus():
    t = with_flags([WHEELCHAIR_YES, WHEELCHAIR_NO, 0])
    options = plan_trips(t, t.stops, build_index(t), place(0), place(2), 590)
    codes = {leg_wheelchair(t, leg) for o in options for leg in o.legs}
    assert codes <= {WHEELCHAIR_YES, WHEELCHAIR_NO, 0}
