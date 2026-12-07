import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geo import attach_coordinates, locate_street  # noqa: E402


def test_locate_street_queries_the_city_and_returns_coordinates():
    asked = []

    def fake_geocode(query):
        asked.append(query)
        return SimpleNamespace(latitude=32.08, longitude=34.77)

    assert locate_street("דיזנגוף", "Tel Aviv", fake_geocode) == (32.08, 34.77)
    assert asked == ["דיזנגוף, Tel Aviv, Israel"]


def test_locate_street_returns_none_when_not_found():
    assert locate_street("nowhere", "Tel Aviv", lambda q: None) is None


def test_attach_keeps_only_placed_streets():
    deals = pd.DataFrame(
        {"street": ["A", "B", "A"], "price": [1, 2, 3], "date": [None, None, None]}
    )
    located = {"A": (32.1, 34.8), "B": None}
    frame = attach_coordinates(deals, located)
    assert list(frame["street"]) == ["A", "A"]
    assert list(frame["lat"]) == [32.1, 32.1]
    assert list(frame["lon"]) == [34.8, 34.8]
