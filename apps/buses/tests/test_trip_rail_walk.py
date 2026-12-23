import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trip_planner as tp  # noqa: E402


def test_access_stops_reaches_a_station_beyond_the_bus_stop_radius():
    stops = pd.DataFrame({"lat": [32.001, 32.009], "lon": [34.8, 34.8]})  # ~110 m, ~1 km
    index = tp.StopIndex(
        order=np.array([0, 1]),
        offsets=np.array([0, 1, 2]),
        bounds=np.array([0, 2]),
        rail=np.array([False, True]),
    )
    assert list(tp.access_stops(stops, index, 32.0, 34.8)["stop"]) == [0, 1]


def test_street_distances_reads_the_table_both_ways(monkeypatch):
    urls = []

    def fake(url):
        urls.append(url)
        towards = "destinations=0" in url
        return {"distances": [[100.0], [None]] if towards else [[100.0, None]]}

    monkeypatch.setattr(tp, "_local_json", lambda url: fake(url))
    points = [(31.1, 34.1), (31.2, 34.2)]
    assert tp.street_distances((31.0, 34.0), points) == [0.1, None]
    assert tp.street_distances((31.0, 34.0), points, towards=True) == [0.1, None]
    assert len(urls) == 2
