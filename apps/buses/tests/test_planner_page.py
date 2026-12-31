"""The planner page's live-feed panel and leave-by countdown, run through Streamlit's AppTest.

The feed is faked (no network). The timetable is the test fixture from test_trip_planner."""

import re
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

BUSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUSES))
sys.path.insert(0, str(BUSES / "tests"))

import realtime  # noqa: E402
from test_realtime import alert, feed, trip_update  # noqa: E402
from test_trip_planner import STOPS, make_table  # noqa: E402

# The page script finds this folder's helpers by itself, whichever tests ran before.
PATHS = f"import sys; sys.path[:0] = [{str(BUSES)!r}, {str(BUSES / 'tests')!r}]\n"
SCRIPT = (
    PATHS
    + """
import dataclasses
import numpy as np
import realtime
from modes import route_planner
from test_trip_planner import make_table, place
from trip_planner import build_index, build_itinerary, plan_trips, street_walk
from functools import partial

table = make_table()
table = dataclasses.replace(table, inst_trip_id=np.array([f"T{i}" for i in range(len(table.inst_route))]))
options = [o for o in plan_trips(table, table.stops, build_index(table), place(0), place(2), 590) if o.transfers]
walker = partial(street_walk, use_streets=False)
it = build_itinerary(table.stops, options[0], place(0), place(2), 590, walker)
route_planner._official_feed(table, table.stops, it)
"""
)


@pytest.fixture
def fake_feed(monkeypatch):
    """Serve the given payloads by URL, and clear the page's 30-second cache between tests."""
    from modes import route_planner

    def use(payloads: dict[str, bytes]):
        monkeypatch.setattr(realtime, "fetch", lambda url, key="", header="": payloads[url])
        monkeypatch.setenv("MOT_GTFSRT_TRIP_UPDATES_URL", "https://feed.test/tu")
        monkeypatch.setenv("MOT_GTFSRT_ALERTS_URL", "https://feed.test/al")
        route_planner._feed.clear()

    yield use
    route_planner._feed.clear()


def _texts(elements):
    return [e.value for e in elements]


def test_panel_says_so_when_no_feed_is_configured(monkeypatch):
    from modes import route_planner

    monkeypatch.delenv("MOT_GTFSRT_TRIP_UPDATES_URL", raising=False)
    route_planner._feed.clear()
    at = AppTest.from_string(SCRIPT).run()
    assert not at.exception
    assert any("not configured" in c for c in _texts(at.caption))


def test_panel_shows_alerts_and_official_delays(fake_feed):
    n_trips = len(make_table().inst_route)
    trips = [
        trip_update(f"T{i}", stops=[(str(s), 120, False) for s in range(len(STOPS))])
        for i in range(n_trips)
    ]
    fake_feed(
        {
            "https://feed.test/tu": feed(*trips),
            "https://feed.test/al": feed(
                alert("A1", route="10", he="סטייה בקו", en="Detour on line 1")
            ),
        }
    )
    at = AppTest.from_string(SCRIPT).run()
    assert not at.exception
    assert any("read just now" in c for c in _texts(at.caption))
    assert any("סטייה בקו" in w.value for w in at.warning)
    assert any("min late at" in c for c in _texts(at.caption))


def test_panel_says_when_the_feed_cannot_be_read(fake_feed, monkeypatch):
    import requests

    monkeypatch.setattr(
        realtime, "fetch", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down"))
    )
    monkeypatch.setenv("MOT_GTFSRT_TRIP_UPDATES_URL", "https://feed.test/tu")
    from modes import route_planner

    route_planner._feed.clear()
    at = AppTest.from_string(SCRIPT).run()
    assert not at.exception
    assert any("did not answer" in c for c in _texts(at.caption))
    assert not at.warning


def test_cancelled_trip_is_an_error(fake_feed):
    n_trips = len(make_table().inst_route)
    cancelled = [trip_update(f"T{i}", cancelled=True) for i in range(n_trips)]
    fake_feed({"https://feed.test/tu": feed(*cancelled), "https://feed.test/al": feed()})
    at = AppTest.from_string(SCRIPT).run()
    assert not at.exception
    assert any("is cancelled" in e.value for e in at.error)


def test_leave_countdown_counts_down_then_warns():
    from ui_components import israel_now

    now = israel_now()
    minute = now.hour * 60 + now.minute
    script = f"""
from modes import route_planner
route_planner._leave_countdown({minute + 25})
route_planner._leave_countdown({minute - 2})
route_planner._leave_countdown({minute - 60})
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    captions = _texts(at.caption)
    assert any(re.search(r"Leave by .* 2[45] min to go", c) for c in captions), captions
    assert any("Time to leave" in w.value for w in at.warning)
    assert any("has passed" in c for c in _texts(at.caption))


def test_active_panel_steps_and_advance():
    script = PATHS + """
import dataclasses
import numpy as np
import streamlit as st
from modes import route_planner
from test_trip_planner import make_table, place
from trip_planner import build_index, build_itinerary, plan_trips, street_walk
from functools import partial

table = make_table()
table = dataclasses.replace(table, inst_trip_id=np.array([f"T{i}" for i in range(len(table.inst_route))]))
index = build_index(table)
options = [o for o in plan_trips(table, table.stops, index, place(0), place(2), 590) if o.transfers]
it = build_itinerary(table.stops, options[0], place(0), place(2), 590,
                     partial(street_walk, use_streets=False))
route_planner._start_route(it.signature)
route_planner._active_panel(table, table.stops, index, it, place(0), place(2), "2026-12-17")
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    assert any("Route started" in m.value for m in at.markdown)
    assert any("Walk to" in m.value for m in at.markdown)
    labels = [b.label for b in at.button]
    assert "I'm at the stop" in labels and "End trip" in labels
