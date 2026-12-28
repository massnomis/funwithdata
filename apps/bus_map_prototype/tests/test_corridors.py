"""Busy corridors: segment aggregation, scheduled departure counts, score,
the /api/corridors shape, and the page wiring. No network: shapes,
positions and timetable rows are injected or faked."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import server
from fastapi.testclient import TestClient

# 19:30 Israel time on a Monday; morning peak is earlier the same day.
NOW = datetime(2026, 12, 28, 17, 30, tzinfo=UTC)
CENTER = (32.08, 34.78)


def stop(stop_id, name, lat, lon):
    return {"id": stop_id, "seq": stop_id, "name": name, "city": "Tel Aviv",
            "coordinates": [lon, lat]}


# A northbound street: stops 1-2-3-4, about 400 m apart.
STREET = [stop(1, "Alpha", 32.0800, 34.7800), stop(2, "Beta", 32.0836, 34.7800),
          stop(3, "Gamma", 32.0872, 34.7800), stop(4, "Delta", 32.0908, 34.7800)]


def entry(line, variant, stops, operator="Dan", operator_ref="3"):
    # Street geometry: the path bends east between stops, so it is
    # visibly not the straight stop-to-stop chain.
    path = []
    for a, b in zip(stops, stops[1:], strict=False):
        path.append(a["coordinates"])
        path.append([(a["coordinates"][0] + b["coordinates"][0]) / 2 + 0.0005,
                     (a["coordinates"][1] + b["coordinates"][1]) / 2])
    path.append(stops[-1]["coordinates"])
    return {"line": line, "operator": operator, "line_ref": int(line) * 10,
            "operator_ref": operator_ref, "gtfs_route_id": variant,
            "shape": {"ride_id": 1, "path": path, "geometry": "gtfs_shape",
                      "stop_path": [s["coordinates"] for s in stops],
                      "stops": stops}}


def test_shared_segment_counts_lines_and_direction():
    entries = [entry("5", 101, STREET), entry("18", 102, STREET),
               entry("61", 103, STREET[::-1])]  # one line runs the other way
    corridors = server.build_corridors(entries, *CENTER, 2000)
    # Same lines on every segment: the street merges into one corridor.
    assert len(corridors) == 1
    c = corridors[0]
    assert c["lines_count"] == 3
    assert {line["line"] for line in c["lines"]} == {"5", "18", "61"}
    assert [s["id"] for s in c["stops"]] == [1, 2, 3, 4]  # dominant direction
    assert c["name"] == "Alpha → Delta"
    assert c["compass"] == "N" and c["arrows"]
    assert c["arrows"][0]["bearing_deg"] == pytest.approx(13, abs=5)  # along the bent street
    assert [d["lines_count"] for d in c["directions"]] == [2, 1]
    assert c["length_m"] == pytest.approx(1200, abs=120)
    # Drawn path is the street slice (bent), not the stop chain.
    assert c["geometry"] == "gtfs_shape"
    assert c["path"] != [s["coordinates"] for s in STREET]
    assert any(abs(pt[0] - 34.7805) < 1e-6 for pt in c["path"])


def test_corridor_without_street_shape_draws_no_line():
    bare = entry("5", 101, STREET)
    bare["shape"] = {"ride_id": 1, "path": [s["coordinates"] for s in STREET],
                     "stops": STREET}  # stops only, no street geometry
    corridors = server.build_corridors([bare], *CENTER, 2000)
    assert len(corridors) == 1
    assert corridors[0]["geometry"] == "missing"
    assert corridors[0]["path"] == [] and corridors[0]["arrows"] == []


def test_segments_with_different_lines_do_not_merge():
    entries = [entry("5", 101, STREET), entry("18", 102, STREET[:3])]
    corridors = server.build_corridors(entries, *CENTER, 2000)
    assert len(corridors) == 2
    assert corridors[0]["lines_count"] == 2  # busiest first
    assert [s["id"] for s in corridors[0]["stops"]] == [1, 2, 3]


def test_radius_and_segment_length_filters():
    far = [stop(9, "Far", 32.20, 34.78), stop(10, "Farther", 32.2036, 34.78)]
    jump = [stop(11, "Here", 32.08, 34.78), stop(12, "Express", 32.11, 34.78)]
    entries = [entry("5", 101, STREET), entry("9", 109, far), entry("7", 107, jump)]
    corridors = server.build_corridors(entries, *CENTER, 2000)
    assert [c["name"] for c in corridors] == ["Alpha → Delta"]


def test_score_is_log_scaled_bounded_and_coloured_green_to_red():
    scores = [server.corridor_score(dph) for dph in (0, 2, 6, 12, 30, 60, 120, 500)]
    assert scores == sorted(scores)
    assert scores[0] == 0 and scores[-1] == 10
    assert 5 < server.corridor_score(12) < 6
    green, red = server.corridor_color(0), server.corridor_color(10)
    assert int(green[3:5], 16) > int(green[1:3], 16)  # green channel wins
    assert int(red[1:3], 16) > int(red[3:5], 16)  # red channel wins


def row(variant, when):
    return {"gtfs_ride__gtfs_route_id": variant,
            "departure_time": when.isoformat(), "arrival_time": when.isoformat()}


def test_count_departures_dedupes_and_windows():
    start = datetime(2026, 12, 28, 5, 0, tzinfo=UTC)  # 07:00 Israel
    rows = [row(101, start + timedelta(minutes=m)) for m in (0, 10, 10, 30, 119, 120)]
    rows += [row(999, start + timedelta(minutes=5))]  # not a corridor variant
    out = server.count_departures(rows, {101}, start, start + timedelta(hours=2))
    assert out == {"total": 4, "per_variant": {101: 4}}


def fake_departures(stop_id, start, end, day):
    """Line 5 every 10 min, line 18 every 20 min, in whatever window asked."""
    rows, when = [], start
    while when < end:
        rows.append(row(101, when))
        if when.minute % 20 == 0:
            rows.append(row(102, when))
        when += timedelta(minutes=10)
    return rows


INDEX = {(50, 3): {"gtfs_route_id": 101, "line": "5", "operator_name": "Dan"},
         (180, 3): {"gtfs_route_id": 102, "line": "18", "operator_name": "Dan"}}


def payload(**kwargs):
    entries = {101: entry("5", 101, STREET), 102: entry("18", 102, STREET)}
    positions = {"buses": [
        {"line_ref": 50, "operator_ref": "3", "lat": 32.081, "lon": 34.780},
        {"line_ref": 180, "operator_ref": "3", "lat": 32.082, "lon": 34.780},
    ]}
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("positions", positions)
    kwargs.setdefault("shape_of", lambda rid, line_ref=None: entries[rid]["shape"])
    kwargs.setdefault("departures_of", fake_departures)
    return server.corridors_payload(*CENTER, 2000, 12, **kwargs)


@pytest.fixture
def routes(monkeypatch):
    # corridors_payload reads route names via peek_routes; fake it so no
    # test ever reaches the real timetable fetch behind it.
    monkeypatch.setattr(server, "peek_routes", lambda: (INDEX, True))
    return INDEX


def test_payload_shape_basis_windows_and_counts(routes):
    out = payload()
    assert out["basis"] == "scheduled"
    assert "Not live" in out["basis_label"]
    assert out["geometry"] == "gtfs_shape"
    assert out["windows"]["morning_peak"]["label"] == "07:00–09:00"
    assert out["windows"]["current_hour"]["label"] == "19:00–20:00"
    assert out["available"] is True and out["warming"] is False
    assert len(out["corridors"]) == 1
    c = out["corridors"][0]
    # Peak: 12 departures of line 5 + 6 of line 18 over 2 hours.
    assert c["departures_morning_peak_total"] == 18
    assert c["departures_morning_peak_per_hour"] == 9.0
    assert c["departures_current_hour"] == 9
    assert c["headway_min_morning_peak"] == pytest.approx(6.7)
    assert c["lines_count"] == 2
    assert c["counted_at_stop_id"] == 1
    assert c["score_basis"] == "morning_peak_departures"
    assert 0 < c["score"] <= 10 and c["color"].startswith("#")
    by_line = {line["line"]: line for line in c["lines"]}
    assert by_line["5"]["departures_morning_peak_per_hour"] == 6.0
    assert by_line["18"]["departures_current_hour"] == 3
    assert "_variant_ids" not in c
    assert all("_variant_ids" not in line for line in c["lines"])


def test_payload_warming_when_shapes_missing(routes):
    out = payload(shape_of=lambda rid, line_ref=None: None)
    assert out["corridors"] == []
    assert out["shapes_missing"] == 2 and out["warming"] is True
    assert "still loading" in out["note"]


def test_payload_no_buses_nearby_is_honest(routes):
    out = payload(positions={"buses": []})
    assert out["corridors"] == [] and out["routes_considered"] == 0
    assert "No live buses" in out["note"]


def test_departure_failure_falls_back_to_lines_only_score(routes):
    def boom(stop_id, start, end, day):
        raise server.UpstreamError("down")

    out = payload(departures_of=boom)
    c = out["corridors"][0]
    assert c["departures_morning_peak_per_hour"] is None
    assert c["score_basis"] == "lines_only" and c["score"] == 1.6


def test_corridors_over_http(monkeypatch, routes):
    server._buckets.clear()
    out = payload()
    monkeypatch.setattr(server, "corridors_payload", lambda *a, **k: out)
    body = TestClient(server.app).get("/api/corridors?lat=32.08&lon=34.78").json()
    assert body["basis"] == "scheduled"
    assert body["corridors"][0]["name"] == "Alpha → Delta"
    # Bare call uses the Tel Aviv default centre; outside Israel is a 400.
    assert TestClient(server.app).get("/api/corridors").status_code == 200
    assert TestClient(server.app).get("/api/corridors?lat=40&lon=34.78").status_code == 400
    assert TestClient(server.app).get("/api/corridors?lat=x").status_code == 400


def test_page_wires_corridors_and_planner_prominence():
    page = (Path(server.__file__).parent / "public" / "index.html").read_text(encoding="utf-8")
    # Plan trip, Race and Corridors are the top three sections, in that order,
    # ahead of the map filter.
    order = [page.index(f'id="{name}"') for name in
             ("plan-section", "race-section", "corridors-section", "filter-section")]
    assert order == sorted(order)
    for needle in ('id="nav-plan"', 'id="nav-race"', 'id="nav-corridors"',
                   'id="corridors-go"', 'id="corridors-list"', 'id="corridor-detail"',
                   "/api/corridors?", '"corridors"', '"corridor-arrows"',
                   "h_corridors:", "corridors_scheduled:"):
        assert needle in page, needle
    assert page.count("h_corridors:") == 3  # English, Hebrew, Arabic
    # Corridor lines are solid, coloured by the server score colour.
    layer = page[page.index('id: "corridors"'):page.index('id: "corridor-arrows"')]
    assert '"line-color": ["get", "color"]' in layer
    assert "line-dasharray" not in layer
    # The 3D tilt toggle from cool-mode.js stays wired (MapLibre pitch).
    assert 'id="cool-toggle"' in page and "ZionCoolMap.attach" in page
