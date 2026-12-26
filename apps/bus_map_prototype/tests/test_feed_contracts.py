import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402


def _row(at, lat):
    return {"id": 1, "lat": lat, "lon": 34.78, "velocity": 10, "recorded_at_time": at,
            "siri_route__line_ref": 1, "siri_route__operator_ref": 5,
            "siri_ride__vehicle_ref": "100", "siri_ride__id": 500}


def test_newest_ping_wins_whatever_the_row_order():
    rows = [_row("2026-12-20T18:00:00+00:00", 32.00),
            _row("2026-12-20T18:05:00+00:00", 32.10),
            _row("2026-12-20T18:02:00+00:00", 32.05)]
    buses = server.build_buses(rows, {})
    assert len(buses) == 1 and buses[0]["lat"] == 32.10


def test_partial_fleet_is_refused(monkeypatch):
    monkeypatch.setattr(server, "stride_get", lambda *a, **k: [{}] * server.ROW_CAP)
    with pytest.raises(server.UpstreamError):
        server.stride_list_all("siri_vehicle_locations/list", {})
