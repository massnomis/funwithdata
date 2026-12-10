import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import adsb  # noqa: E402
import pytest

FLIGHTROUTE = {
    "airline": {"name": "El Al Israel Airlines", "country_iso": "IL"},
    "origin": {
        "iata_code": "CDG",
        "name": "Charles de Gaulle",
        "latitude": 49.0128,
        "longitude": 2.55,
    },
    "destination": {
        "iata_code": "TLV",
        "name": "Ben Gurion",
        "latitude": 32.0114,
        "longitude": 34.8867,
    },
}


def test_route_summary_has_codes_names_coordinates_and_airline():
    summary = adsb.route_summary(FLIGHTROUTE)
    assert summary["From"] == "CDG"
    assert summary["To"] == "TLV"
    assert summary["From_lat"] == 49.0128
    assert summary["To_lon"] == 34.8867
    assert summary["Airline"] == "El Al Israel Airlines"
    assert summary["airline_country"] == "IL"


def test_route_summary_fills_missing_parts():
    summary = adsb.route_summary({"origin": {"iata_code": "ETM", "name": "Ramon"}})
    assert summary["From"] == "ETM"
    assert summary["To"] == "???"
    assert summary["To_Name"] == "Unknown"
    assert summary["To_lat"] is None
    assert summary["Airline"] == ""


def test_is_israeli_by_country_or_callsign_prefix():
    assert adsb.is_israeli("ELY84", "")  # El Al by callsign
    assert adsb.is_israeli("AIZ828", "")  # Arkia by callsign
    assert adsb.is_israeli("XYZ1", "IL")  # any carrier registered in Israel
    assert not adsb.is_israeli("BAW1", "GB")


def test_great_circle_starts_and_ends_at_the_airports():
    path = adsb.great_circle(32.0114, 34.8867, 49.0128, 2.55, points=8)
    assert len(path) == 9
    assert path[0] == pytest.approx([34.8867, 32.0114])
    assert path[-1] == pytest.approx([2.55, 49.0128])


def test_great_circle_same_place_is_two_points():
    assert adsb.great_circle(32.0, 34.0, 32.0, 34.0) == [[34.0, 32.0], [34.0, 32.0]]


def test_distance_tlv_to_cdg_is_about_1780_nm():
    assert adsb.distance_nm(32.0114, 34.8867, 49.0128, 2.55) == pytest.approx(1780, abs=15)


def test_route_progress_at_origin_halfway_and_destination():
    cdg, tlv = (49.0128, 2.55), (32.0114, 34.8867)
    assert adsb.route_progress(*cdg, *tlv, *cdg) == pytest.approx(0)
    assert adsb.route_progress(*cdg, *tlv, *tlv) == pytest.approx(1)
    middle = adsb.great_circle(*cdg, *tlv, points=2)[1]  # [lon, lat]
    assert adsb.route_progress(*cdg, *tlv, middle[1], middle[0]) == pytest.approx(0.5, abs=0.01)


def test_route_summary_has_city_names():
    route = {"origin": {"iata_code": "ETM", "municipality": "Eilat"}}
    summary = adsb.route_summary(route)
    assert summary["From_City"] == "Eilat"
    assert summary["To_City"] == ""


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
        return {"ELY1": FLIGHTROUTE} if "ELY1" in callsigns else {}

    cache = adsb.RouteCache(fetch=fake_fetch)
    first = cache.lookup(["ELY1", "XYZ9"])
    assert set(first) == {"ELY1"}
    assert first["ELY1"]["To"] == "TLV"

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


def test_route_cache_limits_lookups_per_call():
    calls = []

    def fake_fetch(callsigns):
        calls.append(list(callsigns))
        return {}

    cache = adsb.RouteCache(fetch=fake_fetch)
    callsigns = [f"ELY{i}" for i in range(adsb.MAX_ROUTE_LOOKUPS + 5)]
    cache.lookup(callsigns)
    assert len(calls[0]) == adsb.MAX_ROUTE_LOOKUPS
    cache.lookup(callsigns)
    assert len(calls[1]) == 5, "the callsigns skipped the first time are looked up next"


def test_routes_treats_404_as_no_route(monkeypatch):
    monkeypatch.setattr(adsb, "_route_lookup", lambda cs: (True, None))
    assert adsb.routes(["ZZZ1"]) == {}


def test_routes_returns_none_when_every_lookup_failed(monkeypatch):
    monkeypatch.setattr(adsb, "_route_lookup", lambda cs: (False, None))
    assert adsb.routes(["ELY1", "AIZ2"]) is None


def test_route_callsign_filter():
    assert adsb.is_route_callsign("ELY1234")
    assert adsb.is_route_callsign("THY21")
    assert not adsb.is_route_callsign("DE")
    assert not adsb.is_route_callsign("N12345")
    assert not adsb.is_route_callsign("")
    assert not adsb.is_route_callsign(None)


def test_sdr_is_not_israeli_and_sun_dor_is_ero():
    assert not adsb.is_israeli("SDR28ML", "SE")  # City Airline of Sweden
    assert adsb.is_israeli("ERO12", "")  # Sun d'Or
    assert adsb.is_israeli("ISR512", "") and adsb.is_israeli("HFA704", "")


def test_aircraft_flags_match_sky_over_israel_and_keep_airlines_separate():
    # Private 4X- / Israeli hex is an Israeli aircraft and not an Israeli airline.
    assert adsb.aircraft_flags("738abc", "4X-ISR", "BDK18", "") == (True, False)
    assert adsb.aircraft_flags("", "", "HFA704", "") == (True, True)
    assert adsb.aircraft_flags("", "", "BBG100", "") == (False, False)  # Bluebird is Greek
    assert adsb.aircraft_flags("4a1234", "SE-RJA", "SDR28ML", "SE") == (False, False)


def test_is_israeli_aircraft_matches_sky_over_israel():
    assert adsb.is_israeli_aircraft(reg="4X-EKP")
    assert adsb.is_israeli_aircraft(hex_id="738123")
    assert adsb.is_israeli_aircraft(callsign="AIZ828")
    assert not adsb.is_israeli_aircraft(hex_id="4a1234", reg="SE-RJA", callsign="SDR28ML")
    assert not adsb.is_israeli_aircraft(hex_id="not-hex")


def test_query_mask_matches_flight_airline_and_airport():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "flight": ["ELY007", "HFA704", "BAW123"],
            "Airline": ["El Al", "Air Haifa", "British Airways"],
            "Route": ["TLV → JFK", "ETM → HFA", "LHR → TLV"],
        }
    )
    cols = ("flight", "Airline", "Route")
    assert adsb.query_mask(frame, "", cols).tolist() == [True, True, True]
    assert adsb.query_mask(frame, "ely", cols).tolist() == [True, False, False]
    assert adsb.query_mask(frame, "hfa", cols).tolist() == [False, True, False]
    assert adsb.query_mask(frame, "tlv", cols).tolist() == [True, False, True]
    assert adsb.query_mask(pd.DataFrame(), "ELY", cols).tolist() == []
