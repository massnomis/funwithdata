import sys
import time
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
    cache.lookup(["ELY1", "XYZ9"])  # background fetch; route appears next refresh
    cache.wait_idle(5)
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
    cache.wait_idle(5)
    cache.lookup(["ELY1"])  # failure was not cached, so it retries
    cache.wait_idle(5)
    assert len(calls) == 2


def test_route_cache_limits_lookups_per_call():
    calls = []

    def fake_fetch(callsigns):
        calls.append(list(callsigns))
        return {}

    cache = adsb.RouteCache(fetch=fake_fetch)
    callsigns = [f"ELY{i}" for i in range(adsb.MAX_ROUTE_LOOKUPS + 5)]
    cache.lookup(callsigns)
    cache.wait_idle(5)
    assert len(calls[0]) == adsb.MAX_ROUTE_LOOKUPS
    cache.lookup(callsigns)
    cache.wait_idle(5)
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


# --- live cell tiling, quota pacing and the tile cache ---------------------


def _tmp_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(adsb, "QUOTA_FILE", tmp_path / "adsb_quota.json")
    monkeypatch.setattr(adsb, "TILES_FILE", tmp_path / "adsb_tiles.json")


def test_cover_cells_inside_one_cell_is_the_centre_itself():
    assert adsb.cover_cells(31.5, 34.9, 250) == [(31.5, 34.9)]


def test_cover_cells_cover_every_point_of_the_disc_within_250_nm():
    import math

    lat, lon = 31.5, 34.9
    for radius in (400, 750, 1000, 2000):
        cells = adsb.cover_cells(lat, lon, radius)
        assert cells[0] == (lat, lon)  # nearest first
        assert len(cells) == len(set(cells))
        assert all(adsb.distance_nm(lat, lon, *c) <= radius + 250 + 1e-6 for c in cells)
        for bearing in range(0, 360, 15):
            for dist in range(0, radius, 50):
                p_lat, p_lon = adsb._destination(lat, lon, dist, math.radians(bearing))
                nearest = min(adsb.distance_nm(p_lat, p_lon, *c) for c in cells)
                assert nearest <= 250.0, (radius, bearing, dist, nearest)


def test_quota_wait_is_zero_before_any_quota_is_known(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    assert adsb.quota_wait_seconds() == 0.0


def test_note_quota_reads_the_rate_limit_headers(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    adsb._note_quota(
        {
            "x-ratelimit-remaining": "465",
            "x-ratelimit-reset": "100",
            "x-ratelimit-limit": "500, 500;w=86400",
        }
    )
    doc = adsb._quota_doc()
    assert doc["remaining"] == 465
    assert doc["limit"] == 500
    assert 95 <= doc["reset_at"] - time.time() <= 100


def test_quota_pacing_spreads_the_remaining_calls_to_the_reset(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 100, "reset_at": now + 10000, "last_call": now})
    assert adsb.quota_wait_seconds(now) == pytest.approx(100, abs=1)
    assert adsb.quota_wait_seconds(now + 101) == 0.0


def test_quota_wait_when_spent_is_time_to_reset(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 0, "reset_at": now + 500})
    assert adsb.quota_wait_seconds(now) == pytest.approx(500, abs=1)


def test_quota_wait_after_spent_reset_has_passed_is_zero(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 0, "reset_at": now - 500, "last_call": now - 1000})
    assert adsb.quota_wait_seconds(now) == 0.0


def test_quota_wait_honours_retry_after(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 10, "reset_at": now + 10000, "retry_after": now + 90})
    assert adsb.quota_wait_seconds(now) == pytest.approx(90, abs=1)


def test_claim_call_takes_one_slot_then_paces(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 100, "reset_at": now + 10000, "last_call": 0})
    assert adsb._claim_call() is True
    assert adsb.quota_wait_seconds() > 0
    assert adsb._claim_call() is False


def test_live_feed_fetches_one_cell_per_refresh_and_merges_them(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    now = time.time()
    adsb._quota_store({"remaining": 100, "reset_at": now + 10000, "last_call": 0})
    calls = []

    def fake_nearby(lat, lon, radius_nm):
        calls.append((lat, lon, radius_nm))
        if (lat, lon) == (31.5, 34.9):
            return [
                {"hex": "aaa", "lat": 31.6, "lon": 34.9},
                {"hex": "dup", "lat": 31.7, "lon": 34.9},
                {"hex": "far", "lat": 40.0, "lon": 34.9},  # ~510 NM away, outside 500
                {"hex": "nopos"},  # no position: dropped
            ]
        return [
            {"hex": "dup", "lat": 31.7, "lon": 34.9},
            {"hex": "bbb", "lat": lat, "lon": lon},
        ]

    monkeypatch.setattr(adsb, "nearby", fake_nearby)
    feed = adsb.LiveFeed()

    records, info = feed.within(31.5, 34.9, 500)
    assert calls == [(31.5, 34.9, 250)]
    assert info["cells_live"] == 1 and info["cells_total"] == 13
    assert {r["hex"] for r in records} == {"aaa", "dup"}

    records, info = feed.within(31.5, 34.9, 500)
    assert len(calls) == 2  # the next stalest cell, still one call per refresh
    assert info["cells_live"] == 2
    assert {r["hex"] for r in records} == {"aaa", "dup", "bbb"}

    # with the pacing saying wait, the last readings are served and no call is made
    adsb._quota_store({"remaining": 10, "reset_at": time.time() + 10000, "last_call": time.time()})
    records, info = feed.within(31.5, 34.9, 500)
    assert len(calls) == 2
    assert info["cells_live"] == 2
    assert {r["hex"] for r in records} == {"aaa", "dup", "bbb"}


def test_paced_cache_keeps_the_last_reading_when_no_new_one_arrives():
    cache = adsb.PacedCache()
    assert cache.get(lambda: None) is None
    assert cache.get(lambda: [{"hex": "a"}]) == [{"hex": "a"}]
    assert cache.get(lambda: None) == [{"hex": "a"}]


def test_live_feed_shares_cells_between_apps_through_the_tiles_file(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    adsb._quota_store({"remaining": 100, "reset_at": time.time() + 10000, "last_call": 0})
    monkeypatch.setattr(
        adsb, "nearby", lambda lat, lon, r: [{"hex": "aaa", "lat": 31.6, "lon": 34.9}]
    )

    first = adsb.LiveFeed()
    records, _ = first.within(31.5, 34.9, 250)
    assert [r["hex"] for r in records] == ["aaa"]

    # The other app runs its own LiveFeed after the first app's call: the pacing (shared
    # quota file) says wait, and the cell it needs is already in the shared tiles file.
    adsb._quota_store({"remaining": 100, "reset_at": time.time() + 10000, "last_call": time.time()})
    calls = []
    monkeypatch.setattr(adsb, "nearby", lambda lat, lon, r: calls.append((lat, lon)))
    second = adsb.LiveFeed()
    records, info = second.within(31.5, 34.9, 250)
    assert calls == []
    assert info["cells_live"] == 1
    assert [r["hex"] for r in records] == ["aaa"]


def test_last_call_is_only_updated_by_requests_that_are_sent(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    monkeypatch.setattr(adsb, "_last_call", {"at": 1.0, "ok": True, "status": 200})
    adsb._quota_store({"remaining": 10, "reset_at": time.time() + 10000, "last_call": time.time()})
    assert adsb.nearby(31.5, 34.9, 250) is None  # paced: no request went out
    assert adsb.last_call() == {"at": 1.0, "ok": True, "status": 200}


def test_route_cache_lookup_never_blocks_on_network():
    import threading

    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow_fetch(callsigns):
        calls.append(list(callsigns))
        started.set()
        release.wait(5)
        return {"ELY1": FLIGHTROUTE}

    cache = adsb.RouteCache(fetch=slow_fetch)
    t0 = time.time()
    assert cache.lookup(["ELY1"]) == {}  # returns cached (empty) at once
    assert time.time() - t0 < 1
    assert started.wait(2)
    # A concurrent lookup for the same callsign must not stampede a second fetch.
    assert cache.lookup(["ELY1"]) == {}
    release.set()
    cache.wait_idle(5)
    assert set(cache.lookup(["ELY1"])) == {"ELY1"}
    assert calls == [["ELY1"]]


def test_live_feed_reports_oldest_tile_and_expires_ancient_tiles(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    adsb._quota_store({"remaining": 10, "reset_at": time.time() + 10000, "last_call": time.time()})
    feed = adsb.LiveFeed()
    now = time.time()
    cells = adsb.cover_cells(31.5, 34.9, 500)
    feed._tiles[cells[0]] = (now, [{"hex": "new", "lat": 31.6, "lon": 34.9}])
    feed._tiles[cells[1]] = (now - 3600, [{"hex": "old", "lat": 31.6, "lon": 34.9}])
    records, info = feed.within(31.5, 34.9, 500)
    assert {r["hex"] for r in records} == {"new"}  # hour-old tile expired, not served as live
    assert info["oldest_fetched_at"] == now
    assert info["stale_cells"] >= 1


def test_live_feed_dedupes_by_newest_tile(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    adsb._quota_store({"remaining": 10, "reset_at": time.time() + 10000, "last_call": time.time()})
    feed = adsb.LiveFeed()
    now = time.time()
    cells = adsb.cover_cells(31.5, 34.9, 500)
    feed._tiles[cells[0]] = (now - 600, [{"hex": "dup", "lat": 31.0, "lon": 34.9}])
    feed._tiles[cells[1]] = (now, [{"hex": "dup", "lat": 31.9, "lon": 34.9}])
    records, info = feed.within(31.5, 34.9, 500)
    assert [r["lat"] for r in records] == [31.9]  # newest record wins
    assert info["oldest_fetched_at"] == now - 600


def test_live_feed_stamps_each_record_with_its_own_tile_time(tmp_path, monkeypatch):
    _tmp_quota(tmp_path, monkeypatch)
    adsb._quota_store({"remaining": 10, "reset_at": time.time() + 10000, "last_call": time.time()})
    feed = adsb.LiveFeed()
    now = time.time()
    cells = adsb.cover_cells(31.5, 34.9, 500)
    feed._tiles[cells[0]] = (now - 30, [{"hex": "fresh", "lat": 31.6, "lon": 34.9}])
    feed._tiles[cells[1]] = (now - 400, [{"hex": "old", "lat": 31.6, "lon": 34.9}])
    records, info = feed.within(31.5, 34.9, 500)
    by_hex = {r["hex"]: r for r in records}
    # Each aircraft keeps the fetch time of the tile it came from, so a mixed-age view
    # can say how old each position really is.
    assert abs(by_hex["fresh"]["tile_fetched_at"] - (now - 30)) < 1e-6
    assert abs(by_hex["old"]["tile_fetched_at"] - (now - 400)) < 1e-6
    assert abs(info["fetched_at"] - (now - 30)) < 1e-6
    assert abs(info["oldest_fetched_at"] - (now - 400)) < 1e-6
    # The stamp is on a copy: the stored tile (shared with the other app) is unchanged.
    assert "tile_fetched_at" not in feed._tiles[cells[0]][1][0]


def test_aircraft_frame_keeps_the_tile_time_column_and_tolerates_its_absence():
    import math

    stamped = adsb.aircraft_frame(
        [{"hex": "a", "lat": 31.0, "lon": 34.9, "alt_baro": 1000, "tile_fetched_at": 5.0}]
    )
    assert stamped["tile_fetched_at"].tolist() == [5.0]
    plain = adsb.aircraft_frame([{"hex": "b", "lat": 31.0, "lon": 34.9, "alt_baro": 1000}])
    assert "tile_fetched_at" in plain.columns
    assert math.isnan(plain["tile_fetched_at"].iloc[0])
