"""The Race page: judging, share links, and the page itself over the test timetable."""

import datetime as dt
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

BUSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUSES))
sys.path.insert(0, str(BUSES / "tests"))

import trip_planner as tp  # noqa: E402
from modes import race  # noqa: E402
from modes import route_planner as rp  # noqa: E402
from test_trip_planner import STOPS, make_table, place  # noqa: E402


def option(arrive: int, leave: int = 600, changes: int = 0) -> tp.Option:
    leg = tp.Leg(0, 0, 0, 1, 0, 1, leave, arrive)
    return tp.Option((leg,) * (changes + 1), leave, arrive, 0.0, 0.0)


def test_best_option_is_earliest_then_shortest():
    early, late = option(620, leave=600), option(640, leave=630)
    assert race.best_option([late, early]) is early
    quick = option(620, leave=610)
    assert race.best_option([early, quick]) is quick
    assert race.best_option([]) is None


@pytest.mark.parametrize(
    ("first", "second", "verdict", "words"),
    [
        (option(620), option(627), (1, 7), "Racer 1 wins by 7 min"),
        (option(627), option(620), (2, 7), "Racer 2 wins by 7 min"),
        (option(620), option(620), ("tie", 0), "It's a tie"),
        (None, option(620), (2, None), "Racer 2 wins: Racer 1 has no ride"),
        (option(620), None, (1, None), "Racer 1 wins: Racer 2 has no ride"),
        (None, None, (None, None), "No winner"),
    ],
)
def test_judge(first, second, verdict, words):
    assert race.judge(first, second) == verdict
    assert race.banner_text(first, second).startswith(words)


def test_share_link_round_trip_and_refusals():
    places = [place(0), place(2), place(4), place(2)]
    decoded, leave_at = race.decode_race(race.encode_race(places, "09:45"))
    assert [p.label for p in decoded] == [p.label for p in places]
    assert leave_at == dt.time(9, 45)
    assert race.decode_race(race.encode_race(places, None))[1] is None
    assert race.decode_race("not base64 json") is None
    assert race.decode_race(race.encode_race(places[:2], None)) is None
    abroad = [tp.Place("Paris", 48.8, 2.3), *places[1:]]
    assert race.decode_race(race.encode_race(abroad, None)) is None


def _clear_caches():
    for cached in (rp._plan, rp._places, rp._base_place_options, rp._index_for):
        cached.clear()


@pytest.fixture
def plans(monkeypatch):
    """The page over the test timetable; returns the list of real planner runs."""
    table = make_table()
    for module in (race, rp):
        monkeypatch.setattr(module, "day_timetable", lambda day: (table, table.stops))
    real, calls = tp.plan_trips, []
    monkeypatch.setattr(tp, "plan_trips", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    _clear_caches()
    yield calls
    _clear_caches()


def run_race(*stop_numbers: int) -> AppTest:
    script = (
        f"import sys; sys.path[:0] = [{str(BUSES)!r}, {str(BUSES / 'tests')!r}]\n"
        "from modes import race\nrace.render()\n"
    )
    at = AppTest.from_string(script, default_timeout=30)
    assert len(STOPS) > max(stop_numbers)
    at.query_params["race"] = race.encode_race([place(i) for i in stop_numbers], "09:45")
    return at.run()


def test_shared_link_runs_the_race(plans):
    at = run_race(0, 2, 4, 2)
    assert not at.exception
    assert any("Racer 1 wins by 32 min" in s.value for s in at.success)
    assert any("Live delays are not included" in c.value for c in at.caption)
    assert [m.value for m in at.metric] == ["10:28", "11:00"]
    assert len(plans) == 2


def test_identical_racers_are_planned_once(plans):
    at = run_race(0, 2, 0, 2)
    assert not at.exception
    assert any("It's a tie" in s.value for s in at.success)
    assert len(plans) == 1


def test_same_start_and_destination_is_refused(plans):
    at = run_race(0, 0, 4, 2)
    assert not at.exception
    assert any("different start and destination" in w.value for w in at.warning)
    assert at.button(key="race_go").disabled
    assert plans == []
