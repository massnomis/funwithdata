import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import adsb  # noqa: E402

AIRPORTS = [
    {"iata": "TLV", "name": "Ben Gurion", "location": "Tel Aviv"},
    {"iata": "LHR", "name": "Heathrow", "location": "London"},
]


def test_parse_routes_list_shape():
    payload = [{"callsign": "ELY1", "_airports": AIRPORTS}, {"callsign": "", "_airports": AIRPORTS}]
    found = adsb.parse_routes(payload)
    assert list(found) == ["ELY1"]


def test_parse_routes_dict_shape_with_list_values():
    payload = {"ELY1": [{"_airports": AIRPORTS}], "BAD": {"no": "airports"}}
    assert list(adsb.parse_routes(payload)) == ["ELY1"]


def test_route_summary_fills_missing_airports():
    summary = adsb.route_summary({"_airports": AIRPORTS[:1]})
    assert summary == {"From": "TLV", "From_Name": "Ben Gurion", "To": "???", "To_Name": "Unknown"}


def test_aircraft_frame_handles_ground_and_missing_columns():
    records = [
        {
            "hex": "a",
            "flight": " ELY1 ",
            "lat": 32.0,
            "lon": 34.8,
            "alt_baro": "ground",
            "gs": "12",
        },
        {"hex": "b", "flight": None, "lat": None, "lon": 35.0, "alt_baro": 30000},
    ]
    df = adsb.aircraft_frame(records)
    assert len(df) == 1  # the row without a latitude is dropped
    row = df.iloc[0]
    assert row["flight"] == "ELY1"
    assert bool(row["on_ground"]) is True
    assert row["alt_baro"] == 0
    assert row["gs"] == 12
    assert row["track"] == 0


def test_aircraft_frame_empty_input():
    df = adsb.aircraft_frame([])
    assert df.empty
    assert {"lat", "lon", "flight", "on_ground"} <= set(df.columns)


def test_route_cache_fetches_once_and_remembers_misses():
    calls = []

    def fake_fetch(callsigns):
        calls.append(list(callsigns))
        return {"ELY1": {"_airports": AIRPORTS}} if "ELY1" in callsigns else {}

    cache = adsb.RouteCache(fetch=fake_fetch)
    first = cache.lookup(["ELY1", "XYZ9"])
    assert set(first) == {"ELY1"}
    assert first["ELY1"]["To"] == "LHR"

    second = cache.lookup(["ELY1", "XYZ9"])
    assert second == first
    assert calls == [["ELY1", "XYZ9"]], "nothing new should be requested the second time"


def test_route_cache_does_not_cache_failures():
    calls = []

    def failing_fetch(callsigns):
        calls.append(callsigns)
        return None

    cache = adsb.RouteCache(fetch=failing_fetch)
    assert cache.lookup(["ELY1"]) == {}
    cache.lookup(["ELY1"])
    assert len(calls) == 2
