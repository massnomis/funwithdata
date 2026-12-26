"""Headline numbers count everyone in the snapshot, not just inside the live radius.

Regression test for P08-A14-01: at the default 250 NM radius the worldwide /
any-distance metrics were computed from a radius-filtered snapshot, so an El Al
flight over London was missing from "Israeli airlines airborne (worldwide)" and
from the Worldwide count.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import headline  # noqa: E402

CENTRE = (31.5, 34.9)  # app.py's default live centre
DEFAULT_RADIUS_NM = 250
MAX_RADIUS_NM = 2000

NEAR_FOREIGN = {"hex": "400001", "flight": "BAW9", "lat": 32.0, "lon": 34.5}
FAR_ISRAELI = {"hex": "738066", "flight": "ELY2", "lat": 51.0, "lon": 0.0}  # over London
FAR_FOREIGN = {"hex": "400002", "flight": "BAW10", "lat": 51.0, "lon": 0.0}
NO_POSITION = {"hex": "738067", "flight": "ELY3", "lat": None, "lon": None}
ALSO_LIVE = {"hex": "738065", "flight": "ELY1", "lat": 32.0, "lon": 34.5}


def test_default_radius_keeps_israeli_airlines_and_counts_everyone():
    world = [NEAR_FOREIGN, FAR_ISRAELI, FAR_FOREIGN, NO_POSITION, ALSO_LIVE]
    kept, worldwide = headline.select_snapshot(
        world, {ALSO_LIVE["hex"]}, *CENTRE, DEFAULT_RADIUS_NM, MAX_RADIUS_NM
    )
    # The far El Al flight feeds the worldwide / any-distance headline numbers;
    # the far foreign flight is still not drawn or listed.
    assert [w["flight"] for w in kept] == ["BAW9", "ELY2", "ELY1"]
    # Worldwide counts the whole snapshot with a position, minus the aircraft
    # already in the live feed: BAW9, ELY2 and BAW10.
    assert worldwide == 3


def test_max_radius_merges_the_whole_snapshot():
    world = [NEAR_FOREIGN, FAR_ISRAELI, FAR_FOREIGN, NO_POSITION]
    kept, worldwide = headline.select_snapshot(world, set(), *CENTRE, MAX_RADIUS_NM, MAX_RADIUS_NM)
    assert [w["flight"] for w in kept] == ["BAW9", "ELY2", "BAW10"]
    assert worldwide == 3


def test_empty_snapshot_counts_zero():
    assert headline.select_snapshot([], set(), *CENTRE, DEFAULT_RADIUS_NM, MAX_RADIUS_NM) == ([], 0)
