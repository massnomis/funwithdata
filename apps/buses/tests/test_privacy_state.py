"""Visitor state stays with the visitor; precise location never leaves coarse.

Saved trips used to be one server file every visitor could read and delete,
and a precise GPS fix was auto-written into the share URL, sent to the public
walking router and kept in process caches. These tests pin the replacement:
per-session saved trips and ~100 m coordinates everywhere off the device.
"""

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trip_planner as tp
import ui_components as ui
from modes import route_planner as rp

PRECISE = tp.Place("My location (near Dizengoff)", 32.123456, 34.765432)
STOP = tp.Place("Dizengoff Center", 32.075123, 34.775123)


def test_payload_coordinates_are_coarse():
    payload = rp._payload(PRECISE, STOP, "2026-12-27", "Now", 600, None, True, False)
    assert payload["a"] == {"label": PRECISE.label, "lat": 32.123, "lon": 34.765}
    assert payload["b"]["lat"] == round(STOP.lat, 3)
    assert payload["b"]["lon"] == round(STOP.lon, 3)


def test_location_trip_is_not_auto_written_to_the_url():
    assert rp._auto_share_ok(PRECISE, STOP) is False
    assert rp._auto_share_ok(STOP, PRECISE) is False
    assert rp._auto_share_ok(STOP, STOP) is True


def test_saved_trips_are_per_session_not_a_shared_file():
    assert not hasattr(rp, "SAVED_TRIPS_FILE")
    alice, bob = {}, {}
    trip = rp._payload(STOP, STOP, "2026-12-27", "Now", 600, None, True, False)
    rp._write_saved([trip], alice)
    assert rp._read_saved(alice) == [trip]
    assert rp._read_saved(bob) == []
    rp._write_saved([], alice)
    assert rp._read_saved(alice) == []


def test_saved_trips_ignore_junk_in_session():
    assert rp._read_saved({"rp_saved_trips": "nope"}) == []
    assert rp._read_saved({"rp_saved_trips": [{"a": {}}, 42, None]}) == [{"a": {}}]


def test_planner_cache_key_place_is_coarse():
    rounded = rp._rounded(PRECISE)
    assert (rounded.lat, rounded.lon) == (32.123, 34.765)
    stop = rp._rounded(STOP)  # a public stop keeps planning accuracy
    assert (stop.lat, stop.lon) == (32.0751, 34.7751)


def test_geolocation_component_sends_only_coarse_coordinates():
    assert "toFixed(3)" in ui._GEO_JS
    assert "toFixed(5)" not in ui._GEO_JS
    coarse = ui.coarse_location({"lat": 32.123456, "lon": 34.765432, "accuracy": 12, "ts": 1})
    assert coarse == {"lat": 32.123, "lon": 34.765, "accuracy": 12, "ts": 1}
    assert ui.coarse_location(None) is None
    assert ui.coarse_location({"lat": "x", "lon": 34.7}) is None


def test_coarse_location_keeps_only_rounded_fix_accuracy_and_time():
    # Extra fields a client sends must not ride into session state, and an
    # out-of-range fix is refused rather than stored.
    coarse = ui.coarse_location(
        {"lat": 32.123456, "lon": 34.765432, "accuracy": 12, "ts": 1,
         "precise_lat": 32.123456, "label": "home"}
    )
    assert coarse == {"lat": 32.123, "lon": 34.765, "accuracy": 12, "ts": 1}
    assert ui.coarse_location({"lat": 999, "lon": 34.7}) is None
    assert ui.coarse_location({"lat": 32.1, "lon": -999}) is None
    assert ui.coarse_location({"lat": 32.123456, "lon": 34.765432,
                               "accuracy": "near"}) == {"lat": 32.123, "lon": 34.765}


def test_old_share_link_coordinates_are_coarsened_on_the_way_in():
    import base64

    trip = {
        "a": {"label": "x", "lat": 32.123456, "lon": 34.765432},
        "b": {"label": "y", "lat": 32.075123, "lon": 34.775123},
    }
    link = base64.urlsafe_b64encode(json.dumps(trip).encode()).decode()
    decoded = rp._decode_trip(link)
    assert decoded["a"] == {"label": "x", "lat": 32.123, "lon": 34.765}
    assert decoded["b"]["lat"] == 32.075


def test_street_walk_fetches_and_caches_only_rounded_points(monkeypatch):
    monkeypatch.setattr(tp, "_walk_cache", {})
    seen = []

    def fetch(lat1, lon1, lat2, lon2):
        seen.append((lat1, lon1, lat2, lon2))
        return 300.0, [[lon1, lat1], [lon2, lat2]]

    leg = tp.street_walk(PRECISE.lat, PRECISE.lon, STOP.lat, STOP.lon, fetch=fetch)
    assert leg.source == "street"
    assert seen == [(32.1235, 34.7654, 32.0751, 34.7751)]  # never the precise fix
    assert list(tp._walk_cache) == [(32.1235, 34.7654, 32.0751, 34.7751, False)]


def test_public_router_fallback_gets_only_rounded_coordinates(monkeypatch):
    urls = []

    def urlopen(req, timeout):
        url = getattr(req, "full_url", req)
        urls.append(url)
        if url.startswith("http://127.0.0.1:5000/"):
            raise OSError("connection refused")
        return io.BytesIO(json.dumps({"distances": [[100.0]]}).encode())

    monkeypatch.setattr(tp.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(tp, "_table_cache", {})
    monkeypatch.setattr(tp, "_router_down_until", 0.0)
    monkeypatch.setattr(tp, "_router_last", 0.0)
    assert tp.street_distances((PRECISE.lat, PRECISE.lon), [(STOP.lat, STOP.lon)]) == [0.1]
    public = [u for u in urls if "routing.openstreetmap.de" in u]
    assert public and "34.7654,32.1235" in public[0]
    assert "32.123456" not in public[0] and "34.765432" not in public[0]
    assert list(tp._table_cache) == [(32.1235, 34.7654, 32.0751, 34.7751, False)]
