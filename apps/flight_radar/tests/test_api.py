import json
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api  # noqa: E402
import schedule  # noqa: E402

NOW = datetime(2026, 12, 23, 14, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
NEAR = {
    "hex": "738065",
    "flight": "ELY1 ",
    "r": "4X-EDA",
    "t": "B789",
    "lat": 32.0,
    "lon": 34.5,
    "alt_baro": "ground",
    "gs": 10,
    "track": 90,
}
AWAY = {"hex": "738066", "flight": "ELY2", "lat": 51.0, "lon": 0.0, "alt_baro": 30000}
FOREIGN_AWAY = {"hex": "400000", "flight": "BAW9", "lat": 51.0, "lon": 0.0, "alt_baro": 1000}


class Feed:
    def __init__(self, records):
        self.records = records

    def within(self, lat, lon, radius):
        return self.records, {"fetched_at": NOW.timestamp() if self.records else None}


class Routes:
    def lookup(self, callsigns):
        return {
            "ELY2": {
                "From": "TLV",
                "To": "LHR",
                "From_City": "Tel Aviv",
                "To_City": "London",
                "From_lat": 32.0,
                "From_lon": 34.9,
                "To_lat": 51.47,
                "To_lon": -0.45,
                "Airline": "El Al",
                "airline_country": "IL",
            }
        }


def table():
    record = {
        "CHOPER": "LY",
        "CHFLTN": "0315",
        "CHAORD": "D",
        "CHSTOL": "2026-12-23T15:00:00",
        "CHPTOL": "2026-12-23T15:30:00",
        "CHLOC1": "LHR",
        "CHLOC1D": "LONDON",
        "CHLOC1T": "LONDON",
        "CHLOCCT": "UK",
        "CHTERM": 3,
        "CHRMINE": "DELAYED",
        "CHOPERD": "EL AL",
    }
    return schedule.parse([record])


def radar(records=(NEAR,), world=(AWAY, FOREIGN_AWAY, NEAR), fetch=table):
    return api.Radar(
        Feed(None if records is None else list(records)),
        Routes(),
        lambda: (list(world), "2026-12-23T11:50:00+00:00"),
        fetch,
        registry={},
    )


def test_live_has_nearby_aircraft_and_israeli_airlines_anywhere():
    answer = radar().live()
    by_flight = {p["flight"]: p for p in answer["planes"]}
    assert set(by_flight) == {"ELY1", "ELY2"}  # no duplicate of ELY1, no foreign flight far away
    assert by_flight["ELY1"]["on_ground"] and by_flight["ELY1"]["alt"] == 0
    assert by_flight["ELY1"]["israeli"] and not by_flight["ELY1"]["world"]
    away = by_flight["ELY2"]
    assert away["world"] and away["to"] == "LHR" and 80 <= away["progress"] <= 100
    assert answer["fetched_at"].startswith("2026-12-23T14:00:00")


def test_live_says_when_the_live_feed_has_not_answered():
    answer = radar(records=None).live()
    assert answer["live_available"] is False and answer["fetched_at"] is None
    assert {p["flight"] for p in answer["planes"]} == {"ELY1", "ELY2"}


def test_board_rows():
    answer = radar().board(NOW)
    assert answer["available"]
    (row,) = answer["flights"]
    assert row["flight"] == "LY 315" and row["direction"] == "departure"
    assert (row["scheduled"], row["expected"], row["delay_min"]) == ("15:00", "15:30", 30)


def test_board_survives_a_dead_data_portal():
    def broken():
        raise RuntimeError("down")

    assert radar(fetch=broken).board(NOW) == {"available": False, "fetched_at": None, "flights": []}


def test_board_is_cached_between_requests():
    calls = []

    def fetch():
        calls.append(1)
        return table()

    board = radar(fetch=fetch)
    board.board(NOW)
    board.board(NOW)
    assert len(calls) == 1


def test_http_error_does_not_leak_internal_details():
    broken = radar()

    def fail():
        raise RuntimeError("secret detail /home/sam/private")

    broken.live = fail
    server = ThreadingHTTPServer(("127.0.0.1", 0), api.make_handler(broken))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with pytest.raises(urllib.error.HTTPError) as failed:
            urllib.request.urlopen(base + "/api/live", timeout=5)
        body = failed.value.read().decode()
        assert failed.value.code == 500
        assert json.loads(body) == {"error": "temporarily unavailable"}
        assert "secret" not in body and "/home/sam" not in body
    finally:
        server.shutdown()
        server.server_close()


def test_http_routes():
    handler = api.make_handler(radar(), world=lambda: b'{"fields": [], "aircraft": []}')
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for path in ("/api/live", "/api/board", "/api/world", "/api/health"):
            with urllib.request.urlopen(base + path, timeout=5) as response:
                json.load(response)
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/etc/passwd", timeout=5)
        assert missing.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as posted:
            urllib.request.urlopen(base + "/api/live", data=b"{}", timeout=5)
        assert posted.value.code == 501  # read-only: no POST
    finally:
        server.shutdown()
        server.server_close()


def test_publish_freshness_uses_the_snapshot_time_not_now():
    published = []
    ok = api.publish_freshness_once(
        load=lambda: ([], "2026-12-28T08:05:19+00:00"),
        publish=lambda at, note, stale: published.append((at, note, stale)),
    )
    assert ok
    at, note, stale = published[0]
    assert at.isoformat() == "2026-12-28T08:05:19+00:00"
    assert (note, stale) == ("OpenSky snapshot", 20 * 60)


def test_publish_freshness_without_a_snapshot_publishes_nothing():
    published = []
    ok = api.publish_freshness_once(
        load=lambda: ([], None),
        publish=lambda *a: published.append(a),
    )
    assert not ok
    assert published == []


def test_health_reports_feed_ages_without_fetching():
    calls = []

    def fetch():
        calls.append(1)
        return table()

    subject = radar(fetch=fetch)
    subject.quota_wait = lambda: 12.34
    subject.live()  # records live-tile state; Feed fetched_at is NOW
    subject.board(NOW)  # fills the board cache (its clock is real time)
    health = subject.health(NOW)
    assert health["ok"] is True
    live = health["feeds"]["live"]
    # The fake feed gives no oldest tile, so live age is honestly unknown.
    assert live["available"] is True and live["age_s"] is None and live["stale"] is True
    world = health["feeds"]["world"]  # snapshot 11:50 UTC = 13:50 Israel, NOW 14:00
    assert world["age_s"] == 600 and world["stale"] is False
    assert health["feeds"]["board"]["fetched_at"] is not None
    assert health["adsb_quota_wait_s"] == 12.3
    assert len(calls) == 1  # health itself fetched nothing


def test_health_before_any_fetch_says_unknown_not_fresh():
    subject = radar(fetch=lambda: (_ for _ in ()).throw(RuntimeError("must not fetch")))
    subject.quota_wait = lambda: 0.0
    health = subject.health(NOW)
    assert health["ok"] is True
    # Live and board were never fetched: unknown age, stale, not faked fresh.
    # The world snapshot is a file read, so its real age shows without a fetch.
    assert health["feeds"]["world"]["age_s"] == 600
    assert health["feeds"]["live"]["available"] is False
    assert health["feeds"]["live"]["age_s"] is None
    assert health["feeds"]["live"]["stale"] is True
    assert health["feeds"]["board"] == {"fetched_at": None, "age_s": None, "stale": True}


def test_health_future_dated_feed_is_flagged_not_age_zero():
    feed = api.Radar._feed(NOW.timestamp() + 3600, NOW.timestamp(), 300)
    assert feed["age_s"] == -3600
    assert feed["stale"] is True and feed["future_dated"] is True
    skew = api.Radar._feed(NOW.timestamp() + 30, NOW.timestamp(), 300)
    assert skew["age_s"] == 0 and skew["stale"] is False and "future_dated" not in skew
