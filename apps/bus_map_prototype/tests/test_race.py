"""The bus race: judging two trips, and how few upstream requests it takes. No network."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import server
from cache import MemoryCache
from fastapi.testclient import TestClient

NOW = datetime(2026, 12, 28, 10, 0, 30, tzinfo=UTC)


def at(minute: int, base: datetime = NOW) -> str:
    return (base.replace(second=0) + timedelta(minutes=minute)).isoformat(timespec="minutes")


def trip(depart: int, arrive: int, line: str = "5", base: datetime = NOW) -> dict:
    return {
        "line": line,
        "operator": "Dan",
        "depart": at(depart, base),
        "arrive": at(arrive, base),
        "minutes": arrive - depart,
    }


def result(*trips, connections=()) -> dict:
    return {"trips": list(trips), "connections": list(connections)}


def connection(depart: int, arrive: int) -> dict:
    return {
        "depart": at(depart),
        "arrive": at(arrive),
        "change_stop": {"id": 7, "name": "Change here"},
        "legs": [trip(depart, depart + 5, "1"), trip(depart + 8, arrive, "2")],
    }


def test_best_option_is_the_earliest_arrival_across_direct_and_transfer():
    best = server.best_option(
        result(trip(5, 40), trip(10, 45), connections=[connection(3, 30)]), NOW
    )
    assert (best["kind"], best["lines"], best["changes"]) == ("transfer", ["1", "2"], 1)
    assert best["change_stop"] == "Change here"
    assert (best["wait_minutes"], best["minutes"], best["journey_minutes"]) == (3, 27, 30)


def test_same_arrival_prefers_the_shorter_trip():
    best = server.best_option(result(trip(2, 30, "slow"), trip(12, 30, "quick")), NOW)
    assert best["lines"] == ["quick"]


def test_departed_buses_from_a_cached_answer_are_skipped():
    best = server.best_option(result(trip(-2, 10), trip(0, 25, "now")), NOW)
    assert best["lines"] == ["now"]
    assert server.best_option(result(trip(-2, 10)), NOW) is None


@pytest.mark.parametrize(
    ("one", "two", "winner", "reason", "margin"),
    [
        (result(trip(5, 20)), result(trip(5, 27)), 1, "arrives_first", 7),
        (result(trip(5, 27)), result(trip(5, 20)), 2, "arrives_first", 7),
        (result(trip(5, 20)), result(trip(9, 20)), "tie", "tie", 0),
        (result(), result(trip(5, 20)), 2, "only_option", None),
        (result(trip(5, 20)), result(), 1, "only_option", None),
        (result(), result(), None, "no_trips", None),
    ],
)
def test_winner(one, two, winner, reason, margin):
    out = server.race_payload([(1, 2, one), (3, 4, two)], NOW)
    assert (out["winner"], out["reason"], out["margin_minutes"]) == (winner, reason, margin)
    assert out["basis"] == "scheduled"
    assert "Live delays are not included" in out["note"]
    assert [r["racer"] for r in out["racers"]] == [1, 2]


# ---- HTTP and upstream call counts ----------------------------------------


@pytest.fixture
def upstream(monkeypatch):
    """A fake Stride: ride 500 runs from every stop to any later-numbered stop asked for."""
    for cache in (server._trips_cache, server._stop_visits_cache, server._stops_cache):
        cache.clear()
    server._buckets.clear()
    calls: list[dict] = []
    start = datetime.now(UTC).replace(second=0, microsecond=0)
    asked: set[int] = set()

    def visit(stop: int) -> dict:
        when = (start + timedelta(minutes=5 + stop)).isoformat()
        return {
            "gtfs_ride_id": 500,
            "gtfs_stop_id": stop,
            "stop_sequence": stop,
            "arrival_time": when,
            "departure_time": when,
            "gtfs_route__route_short_name": "18",
            "gtfs_ride__gtfs_route_id": 9,
        }

    def fake(endpoint, params):
        calls.append(params)
        if "gtfs_stop_ids" in params:
            asked.add(int(params["gtfs_stop_ids"]))
            return [visit(int(params["gtfs_stop_ids"]))]
        return [visit(stop) for stop in sorted(asked)]

    monkeypatch.setattr(server, "stride_list_all", fake)
    yield calls
    for cache in (server._trips_cache, server._stop_visits_cache, server._stops_cache):
        cache.clear()


def get(path: str):
    return TestClient(server.app).get(path)


def test_race_over_http(upstream):
    body = get("/api/race?from1=1&to1=9&from2=2&to2=9").json()
    assert body["winner"] == "tie"  # one bus, both riders arrive together
    assert body["racers"][0]["option"]["lines"] == ["18"]
    assert body["racers"][0]["from_stop"] == {"id": 1, "name": "", "city": ""}


def test_stop_names_come_from_an_already_loaded_stop_list(upstream):
    server._stops_cache.get(server.local_today(), lambda: [{"id": 1, "name": "A", "city": "C"}])
    body = get("/api/race?from1=1&to1=9&from2=2&to2=9").json()
    assert body["racers"][0]["from_stop"] == {"id": 1, "name": "A", "city": "C"}


@pytest.mark.parametrize(
    "query",
    [
        "from1=1&to1=1&from2=2&to2=3",
        "from1=1&to1=2&from2=3&to2=3",
        "from1=1&to1=2&from2=3",
        "from1=x&to1=2&from2=3&to2=4",
    ],
)
def test_bad_race_requests_are_400_without_upstream_calls(upstream, query):
    assert get(f"/api/race?{query}").status_code == 400
    assert upstream == []


# (query, upstream calls without the per-stop cache, with it). Each
# count includes one stop-index load, which nearby-stop expansion in
# the planner needs; it is cached, so a repeat race still costs nothing.
CALL_COUNTS = {
    "identical legs": ("from1=1&to1=9&from2=1&to2=9", 4, 4),
    "same destination": ("from1=1&to1=9&from2=2&to2=9", 7, 6),
    "same start": ("from1=1&to1=8&from2=1&to2=9", 7, 6),
    "nothing shared": ("from1=1&to1=8&from2=2&to2=9", 7, 7),
}


@pytest.mark.parametrize("per_stop_cache", [False, True])
@pytest.mark.parametrize("case", CALL_COUNTS)
def test_upstream_calls_per_race(upstream, monkeypatch, case, per_stop_cache):
    query, without, with_cache = CALL_COUNTS[case]
    if not per_stop_cache:  # the old behaviour: every trip search fetched both its stops
        monkeypatch.setattr(server, "_stop_visits_cache", MemoryCache(ttl=0))
    assert get(f"/api/race?{query}").status_code == 200
    assert len(upstream) == (with_cache if per_stop_cache else without)
    assert get(f"/api/race?{query}").status_code == 200  # a repeat costs nothing
    assert len(upstream) == (with_cache if per_stop_cache else without)


def test_one_positions_load_serves_many_area_requests(monkeypatch):
    server._positions_cache.clear()
    server._last_good.clear()
    server._buckets.clear()
    loads = []
    monkeypatch.setattr(
        server, "fetch_position_rows", lambda now: (loads.append(now), ([], 6, False))[1]
    )
    monkeypatch.setattr(server, "peek_routes", lambda: ({}, False))
    monkeypatch.setattr(server, "peek_delays", lambda: ({}, None))
    monkeypatch.setattr(server, "note_feed", lambda healthy: None)
    client = TestClient(server.app)
    for y in range(318, 327):
        assert client.get(f"/api/area?y={y}&x=347").status_code == 200
    assert len(loads) == 1
    server._positions_cache.clear()
    server._last_good.clear()


def test_page_wires_the_race():
    page = (Path(server.__file__).parent / "public" / "index.html").read_text(encoding="utf-8")
    for needle in ('id="race-go"', "/api/race?", "from1=", 'q.set("race"', "race_wins:"):
        assert needle in page
    assert page.count("race_wins:") == 3  # English, Hebrew, Arabic
