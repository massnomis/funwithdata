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


# ---------------------------------------------------------------------------
# Smart race: live judging, confidence, handicap, rematch, share, alerts
# ---------------------------------------------------------------------------

import base64  # noqa: E402
import json  # noqa: E402

import pandas as pd  # noqa: E402
from api_client import StrideAPIError  # noqa: E402


def result(arrive, *, live=False, confidence=None):
    return race.RacerResult(
        option=option(int(arrive)) if arrive is not None else None,
        arrive_min=None if arrive is None else float(arrive),
        scheduled_arrive_min=None if arrive is None else int(arrive),
        confidence=confidence,
        live=live,
    )


def test_handicap_moves_judging_not_arrivals():
    assert race.judge_arrivals(628, 660, (0, 32)) == ("tie", 0.0)
    assert race.judge_arrivals(628, 660, (0, 40)) == (2, 8.0)
    assert race.judge_arrivals(None, 660, (30, 0)) == (2, None)
    banner = race.smart_banner([result(628), result(660)], (0, 32))
    assert banner == "It's a tie (after head start: Racer 2 32 min)"
    assert race.smart_banner([result(620.4), result(620.9)]) == "Racer 1 wins by under a minute"


def test_verdict_and_fair_handicap():
    low = tp.Confidence(40, ())
    high = tp.Confidence(90, ())
    assert "Too close to call" in race.verdict_label(3, [high, high])
    assert "Low confidence" in race.verdict_label(9, [high, low])
    assert "Clear favourite" in race.verdict_label(12, [high, high])
    assert race.suggested_handicap(628, 660) == (2, race.MAX_HANDICAP_MIN)
    assert race.suggested_handicap(660, 640) == (1, 20)
    assert race.suggested_handicap(640, 640) is None
    assert race.suggested_handicap(None, 640) is None


def test_alert_messages_lead_change_and_leave_by():
    alerts = race.alert_messages(1, 2, [600, 700], 596)
    assert [words for _key, words in alerts] == [
        "Lead change: Racer 2 is ahead now.",
        "Racer 1: leave by 10:00 (4 min to go).",
    ]
    assert race.alert_messages(2, 2, [600], 600)[0][1].startswith("Racer 1: time to leave")
    assert race.alert_messages(None, 1, [None, 700], 600) == []


def test_share_link_carries_handicap_and_old_links_still_open():
    places = [place(0), place(2), place(4), place(2)]
    decoded, leave_at, handicap = race.decode_race_full(
        race.encode_race(places, "09:45", (0, 12))
    )
    assert [p.label for p in decoded] == [p.label for p in places]
    assert leave_at == dt.time(9, 45)
    assert handicap == (0, 12)
    old = base64.urlsafe_b64encode(
        json.dumps(
            {
                "p": [{"label": p.label, "lat": p.lat, "lon": p.lon} for p in places],
                "t": None,
            }
        ).encode()
    ).decode()
    assert race.decode_race_full(old)[2] == (0, 0)
    assert race.decode_race_full(race.encode_race(places, None, (0, 99))) is None
    assert race.same_plan(
        race.encode_race(places, None, (0, 0)), race.encode_race(places, None, (5, 0))
    )
    assert not race.same_plan(
        race.encode_race(places, None), race.encode_race(places, "09:45")
    )


def _planned_pair(table):
    index = tp.build_index(table)
    first = race.best_option(tp.plan_trips(table, table.stops, index, place(0), place(2), 585))
    second = race.best_option(tp.plan_trips(table, table.stops, index, place(4), place(2), 585))
    return index, [first, second]


def _late_bus_pings():
    """Racer 1's first bus (route_id 10, 10:00 trip) still at its first stop at 10:10."""
    return pd.DataFrame(
        [
            {
                "vehicle": "v1",
                "line_ref": 10,
                "bearing": 90.0,
                "lat": STOPS[0][0],
                "lon": STOPS[0][1],
                "recorded_at_time": pd.Timestamp("2026-12-28 08:10", tz="UTC"),
                "siri_ride__scheduled_start_time": pd.Timestamp(
                    "2026-12-28 08:00", tz="UTC"
                ),
            }
        ]
    )


def test_live_results_one_shared_fetch_and_missed_change():
    table = make_table()
    index, options = _planned_pair(table)
    assert [o.arrive_min for o in options] == [628, 660]  # Racer 1 wins on the timetable
    calls = []

    def fetch(route_ids, lookback):
        calls.append((route_ids, lookback))
        return _late_bus_pings(), lookback, 30.0

    results, freshness, error = race.live_results(
        table,
        table.stops,
        index,
        options,
        585,
        fetch=fetch,
        now=pd.Timestamp("2026-12-28 08:10", tz="UTC"),
    )
    assert error is None
    assert calls == [((10, 11, 12), 10)]  # both racers' lines, one fetch
    assert "newest report 30 s ago" in freshness
    assert results[0].bases[0] == "this bus"
    assert results[0].missed_change  # 10 min late: the 10:18 change is gone, next is 11:40
    assert results[0].arrive_min == 710
    assert results[1].arrive_min == 660
    assert results[1].bases == ("timetable only",)
    assert race.judge_arrivals(results[0].arrive_min, results[1].arrive_min) == (2, 50.0)
    assert all(r.confidence is not None for r in results)


def test_live_failure_falls_back_to_timetable_and_says_so():
    table = make_table()
    index, options = _planned_pair(table)

    def fetch(route_ids, lookback):
        raise StrideAPIError("down")

    results, freshness, error = race.live_results(
        table, table.stops, index, options, 585, fetch=fetch
    )
    assert freshness is None
    assert "judged on the timetable" in error
    assert [r.arrive_min for r in results] == [628.0, 660.0]
    assert not any(r.live for r in results)


def run_shared(stop_numbers, leave_at="09:45", handicap=(0, 0)) -> AppTest:
    script = (
        f"import sys; sys.path[:0] = [{str(BUSES)!r}, {str(BUSES / 'tests')!r}]\n"
        "from modes import race\nrace.render()\n"
    )
    at = AppTest.from_string(script, default_timeout=30)
    at.query_params["race"] = race.encode_race(
        [place(i) for i in stop_numbers], leave_at, handicap
    )
    return at.run()


def test_page_shows_confidence_fair_handicap_and_share_summary(plans):
    at = run_shared((0, 2, 4, 2))
    assert not at.exception
    assert any("Confidence:" in m.value for m in at.markdown)
    assert any("Fair handicap: a 30 min head start for Racer 2" in c.value for c in at.caption)
    assert any("gap would remain" in c.value for c in at.caption)
    assert any("In-page alerts while this tab stays open" in c.label for c in at.checkbox)
    assert any("Race: Stop 0" in c.value and "Racer 1 wins by 32 min" in c.value
               for c in at.code)


def test_page_handicap_from_share_link_ties_the_race(plans):
    at = run_shared((0, 2, 4, 2), handicap=(0, 30))
    assert not at.exception
    # 660 - 30 = 630 against 628: Racer 1 still wins, by 2, head start named.
    assert any(
        "Racer 1 wins by 2 min (after head start: Racer 2 30 min)" in s.value
        for s in at.success
    )
    assert any("Counts as **10:30**" in m.value for m in at.markdown)
    assert any("Too close to call" in c.value for c in at.caption)


def test_page_rematch_swap_and_reverse(plans):
    at = run_shared((0, 2, 4, 2))
    at.button(key="race_swap").click().run()
    assert not at.exception
    assert any("Racer 2 wins by 32 min" in s.value for s in at.success)
    at.button(key="race_reverse").click().run()
    assert not at.exception
    # Reversed after the swap: 2->4 and 2->0, neither direction runs.
    assert any("No winner" in s.value for s in at.info)


def test_page_live_race_flips_the_winner(plans, monkeypatch):
    monkeypatch.setattr(
        race,
        "israel_now",
        lambda: pd.Timestamp("2026-12-28 09:45", tz="Asia/Jerusalem"),
    )
    calls = []

    def fetch(route_ids, lookback):
        calls.append(route_ids)
        return _late_bus_pings(), lookback, 30.0

    monkeypatch.setattr(race, "fetch_line_pings_adaptive", fetch)
    at = run_shared((0, 2, 4, 2), leave_at=None)
    assert not at.exception
    assert calls and set(calls) == {(10, 11, 12)}
    assert any("Racer 2 wins by 50 min" in s.value for s in at.success)
    assert any("Live-adjusted arrivals" in c.value for c in at.caption)
    assert [m.value for m in at.metric] == ["11:50", "11:00"]
    assert any("misses the change" in w.value for w in at.warning)
    assert any("the very vehicle, live" in m.value for m in at.markdown)


def test_page_rematch_now_judges_live(plans, monkeypatch):
    monkeypatch.setattr(
        race,
        "israel_now",
        lambda: pd.Timestamp("2026-12-28 09:45", tz="Asia/Jerusalem"),
    )
    empty = pd.DataFrame(
        columns=[
            "vehicle", "line_ref", "lat", "lon",
            "recorded_at_time", "siri_ride__scheduled_start_time",
        ]
    )
    monkeypatch.setattr(
        race, "fetch_line_pings_adaptive", lambda ids, lookback: (empty, lookback, None)
    )
    at = run_shared((0, 2, 4, 2))
    assert any("Live delays are not included" in c.value for c in at.caption)
    at.button(key="race_rematch_now").click().run()
    assert not at.exception
    assert any("Racer 1 wins by 32 min" in s.value for s in at.success)
    assert any("Live-adjusted arrivals" in c.value for c in at.caption)


def test_direction_words_next_stops_and_terminus():
    table = make_table()
    index, options = _planned_pair(table)
    first, second = options[0].legs
    assert race.leg_terminus(table, table.stops, index, first) == "Stop 1, Town"
    assert race.leg_terminus(table, table.stops, index, second) == "Stop 2, Town"
    assert race.direction_words(table, table.stops, index, first) == (
        "towards Stop 1, Town · next stops: Stop 1, Town 10:10"
    )
    assert [name for _s, _m, name in race.leg_stops(table, table.stops, options[1].legs[0])] == [
        "Stop 4, Town", "Stop 2, Town",
    ]


def test_shape_coverage_counts_straight_fallback():
    table = make_table()  # the test store carries no GTFS shapes: every stretch is straight
    _index, options = _planned_pair(table)
    assert race.shape_coverage(table, options[0].legs[0]) == (0, 1)
    assert race.shape_coverage(table, options[1].legs[0]) == (0, 1)


def test_arrow_marks_point_the_way_of_travel():
    east = race.arrow_marks([[34.0, 32.0], [34.1, 32.0]])
    assert east and all(abs(m["bearing"] - 90) < 1 for m in east)
    assert all(m["angle"] == -m["bearing"] for m in east)
    north = race.arrow_marks([[34.0, 32.0], [34.0, 32.1]])
    assert north and all(m["bearing"] < 1 or m["bearing"] > 359 for m in north)
    west = race.arrow_marks([[34.1, 32.0], [34.0, 32.0]])
    assert west and all(abs(m["bearing"] - 270) < 1 for m in west)
    assert race.arrow_marks([[34.0, 32.0]]) == []
    assert race.compass_words(0) == "north"
    assert race.compass_words(90) == "east"
    assert race.compass_words(225) == "south-west"


def test_page_shows_direction_next_stops_and_shape_fallback(plans):
    at = run_shared((0, 2, 4, 2))
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("Direction: towards Stop 1, Town" in c for c in captions)
    assert any("next stops:" in c for c in captions)
    assert any(
        "geometry missing" in c and "dashed schematic" in c and "0 of 3" in c for c in captions
    ), captions
    assert any("Stops on this ride, in order" in e.label for e in at.expander)
    assert any("1. 10:00 Stop 0, Town — get on here" in m.value for m in at.markdown)


def test_page_live_vehicle_heading_on_card(plans, monkeypatch):
    monkeypatch.setattr(
        race,
        "israel_now",
        lambda: pd.Timestamp("2026-12-28 09:45", tz="Asia/Jerusalem"),
    )
    monkeypatch.setattr(
        race,
        "fetch_line_pings_adaptive",
        lambda ids, lookback: (_late_bus_pings(), lookback, 30.0),
    )
    at = run_shared((0, 2, 4, 2), leave_at=None)
    assert not at.exception
    assert any(
        "Vehicle now: heading east (90°)" in c.value for c in at.caption
    ), [c.value for c in at.caption]
