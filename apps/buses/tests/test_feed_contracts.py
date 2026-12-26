"""A gutted GTFS/Stride answer must be refused, not swapped in as fresh."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gtfs_feed  # noqa: E402
from api_client import StrideAPIError, StrideClient  # noqa: E402
from gtfs_timetable import _check_stops  # noqa: E402


def _arrays(routes=500, points=5000):
    return {"route_ids": np.arange(routes), "coords": np.zeros((points, 2))}


def test_gutted_gtfs_store_is_refused():
    with pytest.raises(ValueError):
        gtfs_feed._check_plausible(_arrays(routes=3), {"a": "b"}, {})
    with pytest.raises(ValueError):  # names collapsed vs the previous store
        gtfs_feed._check_plausible(_arrays(), {str(i): "x" for i in range(200)}, {"names": 5000})
    gtfs_feed._check_plausible(_arrays(), {str(i): "x" for i in range(500)}, {"routes": 480, "names": 490})


def test_blank_city_stops_file_is_refused():
    stops = pd.DataFrame({
        "city": [""] * 900 + ["חיפה"] * 100,
        "name": ["תחנה"] * 1000,
        "lat": [32.8] * 1000,
        "lon": [35.0] * 1000,
    })
    with pytest.raises(ValueError):
        _check_stops(stops)
    stops["city"] = ["חיפה"] * 999 + [""]  # the rail-station scale is fine
    _check_stops(stops)


def test_stride_non_list_answer_is_a_failure_not_empty(monkeypatch):
    client = StrideClient.__new__(StrideClient)
    client.deadline = 20
    monkeypatch.setattr(client, "get", lambda *a, **k: {"detail": "drifted"})
    with pytest.raises(StrideAPIError):
        client.list_all("gtfs_stops/list")


def test_stride_partial_answer_is_refused(monkeypatch):
    client = StrideClient.__new__(StrideClient)
    client.deadline = 20
    monkeypatch.setattr(client, "get", lambda *a, **k: [{"id": 1}] * 10)
    with pytest.raises(StrideAPIError):
        client.list_all("gtfs_stops/list", page_size=10)
