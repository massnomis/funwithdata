"""Walking routes come from the local OSRM foot router first, the public one if it fails."""

import io
import json

import pytest
import trip_planner as tp

ROUTE = {
    "routes": [{"distance": 250.0, "geometry": {"coordinates": [[34.1, 32.1], [34.102, 32.1]]}}]
}


def fake_urlopen(calls, local_up):
    def urlopen(req, timeout):
        url = getattr(req, "full_url", req)
        calls.append((url, timeout))
        if url.startswith("http://127.0.0.1:5000/") and not local_up:
            raise OSError("connection refused")
        return io.BytesIO(json.dumps(ROUTE).encode())

    return urlopen


def test_local_router_is_used_first_with_a_short_timeout(monkeypatch):
    calls = []
    monkeypatch.setattr(tp.urllib.request, "urlopen", fake_urlopen(calls, local_up=True))
    metres, coords = tp._osrm_fetch(32.1, 34.1, 32.1, 34.102)
    assert (metres, len(coords)) == (250.0, 2)
    assert calls == [
        (
            "http://127.0.0.1:5000/route/v1/foot/34.1,32.1;34.102,32.1?overview=full&geometries=geojson",
            tp.LOCAL_WALK_TIMEOUT_S,
        )
    ]
    assert 3 <= tp.LOCAL_WALK_TIMEOUT_S <= 4


def test_public_router_answers_when_the_local_one_fails(monkeypatch):
    calls = []
    monkeypatch.setattr(tp.urllib.request, "urlopen", fake_urlopen(calls, local_up=False))
    monkeypatch.setattr(tp, "_router_down_until", 0.0)
    monkeypatch.setattr(tp, "_router_last", 0.0)
    assert tp._osrm_fetch(32.1, 34.1, 32.1, 34.102)[0] == 250.0
    assert [url.split("/")[2] for url, _ in calls] == ["127.0.0.1:5000", "routing.openstreetmap.de"]


@pytest.mark.parametrize("local_up", [True, False])
def test_walking_table_is_local_first_then_public(monkeypatch, local_up):
    calls = []
    table = {"distances": [[100.0, 200.0]]}

    def urlopen(req, timeout):
        url = getattr(req, "full_url", req)
        calls.append(url.split("/")[2])
        if url.startswith("http://127.0.0.1:5000/") and not local_up:
            raise OSError("connection refused")
        return io.BytesIO(json.dumps(table).encode())

    monkeypatch.setattr(tp.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(tp, "_table_cache", {})
    monkeypatch.setattr(tp, "_router_down_until", 0.0)
    monkeypatch.setattr(tp, "_router_last", 0.0)
    assert tp.street_distances((32.1, 34.1), [(32.2, 34.2), (32.3, 34.3)]) == [0.1, 0.2]
    assert calls == ["127.0.0.1:5000"] + ([] if local_up else ["routing.openstreetmap.de"])
