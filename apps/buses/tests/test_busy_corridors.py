"""Busy corridors: scoring, the bus2 payload, local fallback, and the page."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

BUSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUSES))

from modes import busy_corridors as bc  # noqa: E402

PATH_A = [[34.78, 32.08], [34.79, 32.09]]
PATH_B = [[34.80, 32.10], [34.81, 32.11]]


def row(name, departures, per_hour, lines="", lines_count=0, path=None, city="",
        geometry="gtfs_shape"):
    return {
        "name": name,
        "from_name": name.split(" – ")[0],
        "to_name": name.split(" – ")[-1],
        "city": city,
        "lines": lines,
        "lines_count": lines_count,
        "departures": departures,
        "per_hour": per_hour,
        "path": path,
        "geometry": geometry if path else "missing",
    }


# ---------------------------------------------------------------------------
# Score and ranking
# ---------------------------------------------------------------------------


def test_score_blends_frequency_and_line_choice():
    assert bc.corridor_score(60, 10, 60, 10) == 10.0
    assert bc.corridor_score(15, 10, 60, 10) == 6.5  # 10*(0.7*sqrt(1/4) + 0.3*1)
    assert bc.corridor_score(60, 0, 60, 10) == 10.0  # unknown lines: frequency alone
    assert bc.corridor_score(0, 5, 60, 10) == 0


def test_ranking_orders_by_score_and_derives_headway():
    ranked = bc.rank_corridors(
        [
            row("Quiet – Side", 20, 10, "5", 1, PATH_B),
            row("Main – Central", 240, 120, "1, 5, 18", 3, PATH_A),
            row("No service – Empty", 0, 0),
            row("", 100, 50),
        ]
    )
    assert list(ranked["name"]) == ["Main – Central", "Quiet – Side"]
    assert list(ranked["rank"]) == [1, 2]
    assert ranked.iloc[0]["score"] == 10.0
    assert ranked.iloc[0]["headway_min"] == 0.5
    assert ranked.iloc[1]["headway_min"] == 6.0


def test_line_count_reads_the_joined_form():
    assert bc.line_count("1, 5, 18") == 3
    assert bc.line_count("1, 5 +9 more") == 11
    assert bc.line_count("") == 0
    assert bc.line_count("1", explicit=7) == 7


# ---------------------------------------------------------------------------
# Local segments (corridor_view / Stride fallback shapes)
# ---------------------------------------------------------------------------


def test_rows_from_local_segments():
    segments = pd.DataFrame(
        [
            {
                "from_name": "Dizengoff",
                "to_name": "Arlozorov",
                "city": "Tel Aviv-Yafo",
                "trips": 180,
                "per_hour": 90.0,
                "lines": "5, 18 +2 more",
                "path": PATH_A,
                "geometry": "gtfs_shape",
            }
        ]
    )
    rows = bc.rows_from_segments(segments, hours=2)
    assert rows[0]["name"] == "Dizengoff – Arlozorov"
    assert rows[0]["departures"] == 180
    assert rows[0]["lines_count"] == 4
    assert rows[0]["path"] == PATH_A
    assert rows[0]["geometry"] == "gtfs_shape"


def test_rows_from_stride_fallback_segments_have_no_invented_lines():
    # corridor_view_from_api segments carry no city and no lines column.
    segments = pd.DataFrame(
        [{"from_name": "A", "to_name": "B", "trips": 30, "per_hour": 15.0,
          "path": PATH_B, "geometry": "gtfs_shape"}]
    )
    rows = bc.rows_from_segments(segments, hours=2)
    assert rows[0]["lines"] == "" and rows[0]["lines_count"] == 0
    assert rows[0]["city"] == ""


def test_invalid_paths_are_not_drawn():
    assert bc._valid_path([[34.78, 32.08]]) is None
    assert bc._valid_path([[2.35, 48.85], [2.36, 48.86]]) is None  # outside Israel
    assert bc._valid_path("not a path") is None
    assert bc._valid_path(PATH_A) == PATH_A


# ---------------------------------------------------------------------------
# bus2 /api/corridors payload
# ---------------------------------------------------------------------------


def test_parse_api_payload_envelopes_and_fields():
    payload = {
        "basis": "scheduled",
        "corridors": [
            {
                "from_name": "Dizengoff",
                "to_name": "Arlozorov",
                "city": "Tel Aviv-Yafo",
                "lines": ["5", {"route_short_name": "18"}, "5"],
                "morning_departures": 180,
                "path": PATH_A,
            },
            {"name": "Frequency only", "per_hour": 30, "lines": "1, 2"},
            {"name": "No counts at all"},
            {"departures": 50},  # unnamed
            "junk",
        ],
    }
    rows = bc.parse_api_payload(payload, hours=2)
    assert [r["name"] for r in rows] == ["Dizengoff – Arlozorov", "Frequency only"]
    assert rows[0]["per_hour"] == 90.0
    assert rows[0]["lines"] == "5, 18" and rows[0]["lines_count"] == 2
    assert rows[1]["departures"] == 60  # derived from frequency x window
    assert bc.parse_api_payload([{"name": "X", "trips": 10}], hours=1)[0]["per_hour"] == 10


def test_parse_api_payload_refuses_a_live_basis():
    payload = {"basis": "live vehicles", "corridors": [{"name": "X", "departures": 10}]}
    assert bc.parse_api_payload(payload, hours=2) == []
    assert bc.parse_api_payload({"unexpected": True}, hours=2) == []
    assert bc.parse_api_payload(None, hours=2) == []


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def test_fetch_bus2_success_and_failures(monkeypatch):
    payload = {"corridors": [{"name": "Main – Central", "departures": 120, "lines": ["5"]}]}
    seen = []

    def ok(url, params=None, timeout=None):
        seen.append((url, params, timeout))
        return FakeResponse(200, payload)

    ranked = bc.fetch_bus2_corridors(
        "Tel Aviv-Yafo", "2026-12-29", 7, 9, getter=ok, url="https://example.test/api/corridors"
    )
    assert ranked.iloc[0]["name"] == "Main – Central"
    assert ranked.iloc[0]["per_hour"] == 60.0
    assert seen[0][1]["area"] == "Tel Aviv-Yafo"

    def down(url, params=None, timeout=None):
        raise requests.ConnectionError("down")

    assert bc.fetch_bus2_corridors("Haifa", "2026-12-29", 7, 9, getter=down,
                                   url="https://example.test/x") is None
    assert bc.fetch_bus2_corridors(
        "Haifa", "2026-12-29", 7, 9,
        getter=lambda *a, **k: FakeResponse(404), url="https://example.test/x",
    ) is None
    assert bc.fetch_bus2_corridors(
        "Haifa", "2026-12-29", 7, 9,
        getter=lambda *a, **k: FakeResponse(200, None), url="https://example.test/x",
    ) is None
    # A strict endpoint that refuses unknown params gets one bare retry.
    calls = []

    def strict(url, params=None, timeout=None):
        calls.append(params)
        return FakeResponse(422) if params else FakeResponse(200, payload)

    assert bc.fetch_bus2_corridors("Haifa", "2026-12-29", 7, 9, getter=strict,
                                   url="https://example.test/x") is not None
    assert len(calls) == 2 and calls[1] is None
    # A payload declaring another area/window is refused, not relabelled.
    other = {"area": "Haifa", "hour_from": 7, "hour_to": 9, **payload}
    assert bc.fetch_bus2_corridors(
        "Tel Aviv-Yafo", "2026-12-29", 7, 9,
        getter=lambda *a, **k: FakeResponse(200, other), url="https://example.test/x",
    ) is None
    # Disabled by configuration: no call at all.
    monkeypatch.setenv("BUS2_CORRIDORS_URL", "off")
    assert bc.fetch_bus2_corridors("Haifa", "2026-12-29", 7, 9, getter=ok) is None


# ---------------------------------------------------------------------------
# Source order: bus2, then local timetable, then Stride, then honest None
# ---------------------------------------------------------------------------


def segments_frame():
    return pd.DataFrame(
        [
            {
                "from_name": "Dizengoff",
                "to_name": "Arlozorov",
                "city": "Tel Aviv-Yafo",
                "trips": 180,
                "per_hour": 90.0,
                "lines": "5, 18",
                "path": PATH_A,
                "geometry": "gtfs_shape",
            }
        ]
    )


def test_load_prefers_bus2(monkeypatch):
    monkeypatch.setattr(
        bc, "bus2_corridors",
        lambda *a: bc.rank_corridors([row("Bus2 – Row", 100, 50, "5", 1, PATH_A)]),
    )
    monkeypatch.setattr(bc, "corridor_view", lambda *a: pytest.fail("local must not run"))
    ranked, source = bc.load_corridors("Tel Aviv-Yafo", "2026-12-29", 7, 9)
    assert source == "bus2"
    assert ranked.iloc[0]["name"] == "Bus2 – Row"


def test_load_falls_back_to_local_timetable(monkeypatch):
    monkeypatch.setattr(bc, "bus2_corridors", lambda *a: None)
    monkeypatch.setattr(bc, "corridor_view", lambda *a: {"segments": segments_frame()})
    ranked, source = bc.load_corridors("Tel Aviv-Yafo", "2026-12-29", 7, 9)
    assert source == "local"
    assert ranked.iloc[0]["departures"] == 180
    assert ranked.iloc[0]["lines"] == "5, 18"


def test_load_country_without_timetable_is_honestly_unavailable(monkeypatch):
    monkeypatch.setattr(bc, "bus2_corridors", lambda *a: None)
    monkeypatch.setattr(bc, "corridor_view", lambda *a: None)
    ranked, source = bc.load_corridors("All of Israel", "2026-12-29", 7, 9)
    assert ranked is None and source is None


def test_load_city_falls_back_to_stride(monkeypatch):
    monkeypatch.setattr(bc, "bus2_corridors", lambda *a: None)
    monkeypatch.setattr(bc, "corridor_view", lambda *a: None)
    monkeypatch.setattr(
        bc, "corridor_view_from_api", lambda *a: {"segments": segments_frame()}
    )
    ranked, source = bc.load_corridors("Haifa", "2026-12-29", 7, 9)
    assert source == "stride"
    assert not ranked.empty


def test_api_geometry_gtfs_shape_accepted_straight_refused():
    base = {"name": "A – B", "departures": 60, "path": PATH_A}
    # Declared GTFS street shape (top level or per corridor): drawn.
    rows = bc.parse_api_payload({"geometry": "gtfs_shape", "corridors": [base]}, hours=2)
    assert rows[0]["geometry"] == "gtfs_shape" and rows[0]["path"] == PATH_A
    rows = bc.parse_api_payload(
        {"corridors": [{**base, "geometry": "gtfs_shape"}]}, hours=2)
    assert rows[0]["path"] == PATH_A
    # Per-corridor declaration beats the payload's.
    rows = bc.parse_api_payload(
        {"geometry": "stop_to_stop",
         "corridors": [{**base, "geometry": "gtfs_shape"}]}, hours=2)
    assert rows[0]["path"] == PATH_A
    # Stop-to-stop / schematic / undeclared: listed, geometry missing, no path.
    for payload in (
        {"geometry": "stop_to_stop", "corridors": [base]},
        {"geometry": "schematic", "corridors": [base]},
        {"corridors": [base]},
        {"corridors": [{**base, "geometry": "straight"}]},
    ):
        rows = bc.parse_api_payload(payload, hours=2)
        assert rows[0]["geometry"] == "missing" and rows[0]["path"] is None
    # Bare end coordinates are a straight line, never synthesised into a path,
    # even under a gtfs_shape declaration with no polyline.
    ends = {"name": "A – B", "departures": 60,
            "from_lat": 32.08, "from_lon": 34.78, "to_lat": 32.09, "to_lon": 34.79}
    rows = bc.parse_api_payload({"geometry": "gtfs_shape", "corridors": [ends]}, hours=2)
    assert rows[0]["path"] is None
    # Ranking also strips any path not declared gtfs_shape.
    ranked = bc.rank_corridors([row("A – B", 60, 30, path=PATH_A, geometry="missing")])
    assert ranked.iloc[0]["geometry"] == "missing"
    assert ranked.iloc[0]["path"] is None


def test_local_segments_missing_geometry_not_drawn():
    segments = pd.DataFrame([
        {"from_name": "A", "to_name": "B", "trips": 30, "per_hour": 15.0,
         "path": PATH_A, "geometry": "missing"},
        {"from_name": "C", "to_name": "D", "trips": 20, "per_hour": 10.0,
         "path": PATH_B},  # undeclared: also missing
    ])
    rows = bc.rows_from_segments(segments, hours=2)
    assert [r["geometry"] for r in rows] == ["missing", "missing"]
    assert all(r["path"] is None for r in rows)


def test_corridor_segments_street_shape_or_missing_never_straight():
    from data_processor import corridor_segments

    visits = pd.DataFrame([
        {"gtfs_ride_id": 1, "stop_sequence": 1, "gtfs_stop_id": 10,
         "lat": 32.08, "lon": 34.78, "name": "A", "gtfs_route__line_ref": 5},
        {"gtfs_ride_id": 1, "stop_sequence": 2, "gtfs_stop_id": 11,
         "lat": 32.09, "lon": 34.79, "name": "B", "gtfs_route__line_ref": 5},
    ])

    class Shapes:
        def between(self, ref, a, b):
            return [[34.78, 32.08], [34.785, 32.085], [34.79, 32.09]]

    shaped = corridor_segments(visits, 2, Shapes())
    assert shaped.iloc[0]["geometry"] == "gtfs_shape"
    assert len(shaped.iloc[0]["path"]) == 3
    missing = corridor_segments(visits, 2, None)
    assert missing.iloc[0]["geometry"] == "missing"
    assert missing.iloc[0]["path"] is None  # no straight stop-to-stop fallback


# ---------------------------------------------------------------------------
# The page itself
# ---------------------------------------------------------------------------


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(bc, "israel_today", lambda: "2026-12-29")
    monkeypatch.setattr(bc, "bus2_corridors", lambda *a: None)
    monkeypatch.setattr(bc, "corridor_view", lambda *a: {"segments": segments_frame()})
    return monkeypatch


def run_page() -> AppTest:
    script = (
        f"import sys; sys.path[:0] = [{str(BUSES)!r}]\n"
        "from modes import busy_corridors\nbusy_corridors.render()\n"
    )
    return AppTest.from_string(script, default_timeout=30).run()


def test_page_renders_list_score_and_scheduled_basis(page):
    at = run_page()
    assert not at.exception
    text = "\n".join(
        [m.value for m in at.markdown] + [c.value for c in at.caption]
    )
    assert "Scheduled timetable only" in text or any(
        "Scheduled timetable only" in str(b.value) for b in at.get("badge")
    ) or "scheduled departures from the GTFS timetable" in text
    assert "not live buses" in text
    assert "Dizengoff – Arlozorov" in text
    assert "180 scheduled departures" in text
    assert "Lines: 5, 18" in text
    assert "counted on this site" in text  # local source, named honestly
    assert "gtfs_shape" in text  # geometry declared, street shape labelled
    frames = [d.value for d in at.dataframe]
    assert frames and "Morning departures" in frames[0].columns
    assert frames[0].iloc[0]["Score"] == 10.0


def test_page_degrades_honestly_without_any_source(page, monkeypatch):
    monkeypatch.setattr(bc, "corridor_view", lambda *a: None)
    at = run_page()  # default area is the whole country
    assert not at.exception
    assert any("still being prepared" in i.value for i in at.info)
    assert not at.dataframe
