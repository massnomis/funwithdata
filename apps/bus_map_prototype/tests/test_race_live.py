"""Live race ETAs: matched buses, honest unknown delay, SSE. No network."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import server
from fastapi.testclient import TestClient

NOW = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)


def at(minute: float) -> str:
    return (NOW + timedelta(minutes=minute)).isoformat(timespec="minutes")


def leg(depart, arrive, line_ref=101, line="5"):
    return {
        "line": line, "operator": "Dan", "line_ref": line_ref, "operator_ref": "3",
        "route_id": 9, "depart": at(depart), "arrive": at(arrive),
        "board": {"id": 1, "name": "A"}, "alight": {"id": 9, "name": "B"},
    }


def scheduled(depart1=10, arrive1=40, depart2=10, arrive2=45):
    def option(depart, arrive, line_ref):
        return {"kind": "direct", "depart": at(depart), "arrive": at(arrive),
                "minutes": arrive - depart, "wait_minutes": depart,
                "journey_minutes": arrive, "changes": 0, "change_stop": None,
                "lines": ["5"], "legs": [leg(depart, arrive, line_ref)]}

    entries = [
        (1, 9, {"trips": [], "connections": []}),
        (2, 9, {"trips": [], "connections": []}),
    ]
    payload = server.race_payload(entries, NOW)
    payload["racers"][0]["option"] = option(depart1, arrive1, 101)
    payload["racers"][1]["option"] = option(depart2, arrive2, 202)
    payload["winner"] = 1 if arrive1 < arrive2 else 2 if arrive2 < arrive1 else "tie"
    return payload


def bus(line_ref=101, delay=0, age_s=60, lat=32.08, lon=34.78, **extra):
    return {
        "id": f"vehicle-{line_ref}", "line": "5", "line_ref": line_ref,
        "operator": "Dan", "operator_ref": "3", "lat": lat, "lon": lon,
        "speed": 36, "bearing": 0, "at": (NOW - timedelta(seconds=age_s)).isoformat(),
        "delay_min": delay, "delay_note": "",
        "scheduled_start_time": at(-20), **extra,
    }


def positions(buses, delays_age=30):
    return {"buses": buses, "fetched_at": NOW.isoformat(), "stale": False,
            "cache_age_s": 1, "median_ping_age_s": 90, "delays_age_s": delays_age}


STOPS = {1: {"id": 1, "name": "A", "city": "", "lat": 32.08, "lon": 34.78},
         2: {"id": 2, "name": "C", "city": "", "lat": 32.09, "lon": 34.79}}


def test_known_delay_moves_eta_and_is_labelled_live():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101, delay=12), bus(202, delay=0)]), STOPS, NOW)
    one, two = (r["live"] for r in out["racers"])
    assert one["eta_arrive"] == at(52) and one["delay_min"] == 12 and one["delay_known"]
    assert one["basis"] == "live_estimated" and one["matched_buses"][0]["projected"]
    assert two["eta_arrive"] == at(45) and two["delay_min"] == 0  # fresh delay list
    assert out["live"]["leader"] == 2 and out["live"]["margin_minutes"] == 7
    assert out["winner"] == 1  # scheduled verdict is untouched


def test_unknown_delay_is_none_never_zero_and_widens_uncertainty():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101), bus(202)], delays_age=None), STOPS, NOW)
    one = out["racers"][0]["live"]
    assert one["delay_min"] is None and not one["delay_known"]
    assert one["eta_arrive"] == at(40)  # scheduled time kept, not faked
    assert one["uncertainty_min"] >= 7 and one["confidence"] == "low"
    assert "Delay unknown for racer 1, 2" in out["live"]["note"]


def test_observed_late_counts_even_when_delay_list_is_stale():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101, delay=9), bus(202, delay=0)], delays_age=9999),
        STOPS, NOW)
    assert out["racers"][0]["live"]["eta_arrive"] == at(49)
    assert out["racers"][1]["live"]["delay_min"] is None


def test_no_matching_bus_keeps_scheduled_basis():
    out = server.enrich_race_live(scheduled(), positions([bus(999)]), STOPS, NOW)
    assert out["racers"][0]["live"]["basis"] == "scheduled"
    assert out["racers"][0]["live"]["matched_buses"] == []
    assert out["live"]["basis"] == "scheduled"


def test_stale_ping_cannot_move_eta():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101, delay=20, age_s=3600), bus(202)]), STOPS, NOW)
    assert out["racers"][0]["live"]["eta_arrive"] == at(40)


def test_too_close_to_call_when_uncertainty_overlaps_margin():
    out = server.enrich_race_live(
        scheduled(arrive1=40, arrive2=42),
        positions([bus(101), bus(202)], delays_age=None), STOPS, NOW)
    assert out["live"]["leader"] == 1
    assert out["live"]["too_close_to_call"] is True
    assert out["live"]["winner"] == "too_close_to_call"


def test_head_start_and_rematch_are_applied_and_echoed():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101), bus(202)]), STOPS, NOW,
        head_starts=(0, 10), rematch_of="race-20261228-a")
    assert out["live"]["leader"] == 2  # 45 - 10 head start beats 40
    assert out["live"]["head_start_min"] == {"1": 0, "2": 10}
    assert out["live"]["rematch_of"] == "race-20261228-a"


def test_leave_now_and_approaching_status():
    soon = server.enrich_race_live(
        scheduled(depart1=3, arrive1=30), positions([bus(101), bus(202)]), STOPS, NOW)
    assert soon["racers"][0]["live"]["status"] == "leave_now"
    near = server.enrich_race_live(
        scheduled(depart1=20, arrive1=50), positions([bus(101), bus(202)]), STOPS, NOW)
    assert near["racers"][0]["live"]["status"] == "approaching"  # bus at the stop


def test_projection_is_decayed_capped_and_labelled():
    projected = server._project_bus(bus(age_s=600), NOW)
    assert projected["projected"] and projected["projected_m"] <= 1000
    assert projected["predicted_lat"] > projected["lat"]  # bearing 0 = north
    still = server._project_bus(bus(speed=0), NOW)
    assert not still["projected"] and still["predicted_lat"] == still["lat"]


def test_positions_unavailable_falls_back_to_scheduled_honestly():
    out = server.enrich_race_live(scheduled(), None, STOPS, NOW)
    assert out["live"]["available"] is False
    assert out["racers"][0]["live"]["eta_arrive"] is None


# ---- HTTP: live params and SSE --------------------------------------------


@pytest.fixture
def http(monkeypatch):
    server._buckets.clear()
    monkeypatch.setattr(
        server, "trips_payload",
        lambda a, b: {"trips": [{
            "line": "5", "operator": "Dan", "line_ref": 101 if a == 1 else 202,
            "operator_ref": "3", "route_id": 9,
            "depart": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(timespec="minutes"),
            "arrive": (datetime.now(UTC) + timedelta(minutes=40 if a == 1 else 45)).isoformat(timespec="minutes"),
            "minutes": 30,
        }], "connections": []},
    )
    monkeypatch.setattr(server, "positions_or_last_good", lambda: positions(
        [bus(101, delay=12, age_s=30), bus(202, age_s=30)]))
    # bus() pings are stamped against NOW; restamp them to real now.
    real = server.positions_or_last_good

    def fresh():
        payload = real()
        for b in payload["buses"]:
            b["at"] = (datetime.now(UTC) - timedelta(seconds=30)).isoformat()
            b["scheduled_start_time"] = (datetime.now(UTC) - timedelta(minutes=20)).isoformat()
        return payload

    monkeypatch.setattr(server, "positions_or_last_good", fresh)
    return TestClient(server.app)


def test_live_race_over_http_with_handicap_and_rematch(http):
    body = http.get(
        "/api/race?from1=1&to1=9&from2=2&to2=9&live=1&handicap_min=10&rematch_of=abc-1"
    ).json()
    assert body["live"]["available"] is True
    assert body["live"]["head_start_min"] == {"1": 0.0, "2": 10.0}
    assert body["live"]["rematch_of"] == "abc-1"
    assert body["racers"][0]["live"]["delay_min"] == 12


def test_scheduled_race_over_http_has_no_live_block(http):
    body = http.get("/api/race?from1=1&to1=9&from2=2&to2=9").json()
    assert "live" not in body and body["basis"] == "scheduled"


def test_race_events_sse_once(http):
    res = http.get("/api/race/events?from1=1&to1=9&from2=2&to2=9&once=1")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert "event: race" in res.text and '"live"' in res.text


@pytest.mark.parametrize("query", [
    "from1=1&to1=9&from2=2&to2=9&live=1&head_start1_min=999",
    "from1=1&to1=9&from2=2&to2=9&live=1&head_start2_min=-5",
    "from1=1&to1=9&from2=2&to2=9&live=1&rematch_of=bad%20label!",
])
def test_bad_live_params_are_400(http, query):
    assert http.get(f"/api/race?{query}").status_code == 400
    assert http.get(f"/api/race/events?{query}").status_code == 400


def test_bad_interval_is_400(http):
    assert http.get(
        "/api/race/events?from1=1&to1=9&from2=2&to2=9&interval_s=1").status_code == 400


def test_page_wires_live_race_alerts_and_rematch():
    page = (Path(server.__file__).parent / "public" / "index.html").read_text(encoding="utf-8")
    for needle in (
        "/api/race/events?", "EventSource", "Notification", "race-alerts",
        "race-rematch", "head_start1_min", "rematch_of", "too_close_to_call",
        "lead_change", "leave_now", "approaching", "race_flip", "race_finish",
    ):
        assert needle in page, needle


# ---- Direction: route polyline, arrows, next stops -------------------------

SHAPE = {
    "ride_id": 1,
    "geometry": "gtfs_shape",
    # Street path through the stops, bending between them.
    "path": [[34.78, 32.08], [34.786, 32.084], [34.79, 32.09],
             [34.796, 32.094], [34.80, 32.10], [34.806, 32.104], [34.81, 32.11]],
    "stop_path": [[34.78, 32.08], [34.79, 32.09], [34.80, 32.10], [34.81, 32.11]],
    "stops": [
        {"id": 1, "seq": 1, "name": "A", "city": "", "coordinates": [34.78, 32.08]},
        {"id": 5, "seq": 2, "name": "Mid1", "city": "", "coordinates": [34.79, 32.09]},
        {"id": 6, "seq": 3, "name": "Mid2", "city": "", "coordinates": [34.80, 32.10]},
        {"id": 9, "seq": 4, "name": "B", "city": "", "coordinates": [34.81, 32.11]},
    ],
}


def test_direction_from_shape_is_street_with_arrows_and_next_stops():
    out = server.enrich_race_live(
        scheduled(), positions([bus(101, lat=32.084, lon=34.786, bearing=45),
                                bus(202)]), STOPS, NOW,
        shape_of=lambda route_id, line_ref=None: SHAPE)
    direction = out["racers"][0]["live"]["directions"][0]
    assert direction["geometry"] == "gtfs_shape"
    assert "Street route path" in direction["geometry_label"]
    assert direction["polyline"][-1] == [34.81, 32.11]
    assert direction["arrows"] and all(0 <= a["bearing_deg"] < 360 for a in direction["arrows"])
    assert direction["compass"] == "NE"  # matched bus bearing wins
    assert [s["name"] for s in direction["next_stops"]] == ["Mid1", "Mid2", "B"]
    assert out["racers"][0]["live"]["matched_buses"][0]["compass"] == "NE"


def test_direction_without_street_shape_is_missing_and_draws_nothing():
    stops = {**STOPS, 9: {"id": 9, "name": "B", "city": "", "lat": 32.11, "lon": 34.81}}
    out = server.enrich_race_live(
        scheduled(), positions([bus(101), bus(202)]), stops, NOW)
    direction = out["racers"][0]["live"]["directions"][0]
    assert direction["geometry"] == "missing"
    assert "no line drawn" in direction["geometry_label"]
    assert direction["polyline"] == [] and direction["arrows"] == []
    assert direction["next_stops"][0]["name"] == "B"  # still named, not drawn


def test_direction_with_no_geometry_says_so():
    out = server.enrich_race_live(
        scheduled(), positions([bus(999)]), {}, NOW)
    direction = out["racers"][0]["live"]["directions"][0]
    assert direction["geometry"] == "missing" and direction["polyline"] == []


def test_bearing_and_compass():
    assert server._bearing_between(32.0, 34.0, 33.0, 34.0) == 0  # due north
    assert server._compass(90) == "E" and server._compass(None) is None


def test_page_wires_direction_arrows():
    page = (Path(server.__file__).parent / "public" / "index.html").read_text(encoding="utf-8")
    for needle in ("bus-arrows", "race-routes", "race-arrows", "race-next-stops",
                   "route-arrows", "drawRaceDirections", "race_next_stops",
                   "gtfs_shape", "race_geometry_missing", "text-rotation-alignment"):
        assert needle in page, needle
