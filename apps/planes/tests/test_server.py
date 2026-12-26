"""The public feed must not echo upstream exception text."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402


def test_public_feed_error_hides_the_exception():
    assert server.public_feed_error(None) is None
    text = server.public_feed_error("URLError: https://adsb.lol/v2/point/secret")
    assert text
    assert "adsb.lol" not in text
    assert "URLError" not in text


def test_schedule_exception_is_not_published():
    cleaned = server._public_schedule(
        {
            "connected": False,
            "error": "URLError: down",
            "message": "The Airports Authority table is not reachable right now.",
            "matched": [],
            "board": [],
        }
    )
    assert cleaned["error"] is None
    assert cleaned["message"].startswith("The Airports Authority")


def test_feed_state_waits_rather_than_reporting_quiet_hours_on_a_fresh_start():
    board = server.Board.__new__(server.Board)
    board._snap = None
    board._error = None
    board._rate_limited = False
    base = {"fetched_at": None, "summary": {"israeli": 0}}
    assert board._feed_state(base)["state"] == "waiting"


def test_security_headers_allow_the_hub_to_embed():
    headers = dict(server.security_headers())
    assert (
        "frame-ancestors https://ziondata.link https://www.ziondata.link"
        in headers["Content-Security-Policy"]
    )
    assert "X-Frame-Options" not in headers
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_fleets_groups_registry_by_owner(monkeypatch, tmp_path):
    import json

    reg = tmp_path / "registry.json"
    reg.write_text(
        json.dumps(
            {
                "aircraft": [
                    {"hex": "a1", "reg": "4X-AAA", "type": "L2J", "owner": "El Al"},
                    {"hex": "a2", "reg": "4X-AAB", "type": "L2J", "owner": "El Al Israel Airlines"},
                    {"hex": "b1", "reg": "4X-BBB", "type": "L1P", "owner": "Private"},
                ]
            }
        )
    )
    monkeypatch.setattr(server, "REGISTRY", reg)
    monkeypatch.setattr(server.israel, "SHARED_OWNERS", tmp_path / "no_owners.json")
    board = server.Board()
    data = board.fleets()
    assert data["registry"] == {"loaded": True, "entries": 3}
    assert [f["count"] for f in data["fleets"]] == [2, 1]
    assert data["fleets"][0]["kind"] == "airline"
    assert {a["reg"] for a in data["fleets"][0]["aircraft"]} == {"4X-AAA", "4X-AAB"}


def test_snapshot_does_not_block_other_callers_behind_a_slow_refresh(monkeypatch):
    """One slow network refresh must not queue every /api/live caller behind it."""
    import threading
    import time

    import feeds
    import timetable

    board = server.Board.__new__(server.Board)
    board._lock = threading.RLock()
    board._snap = {
        "fetched_at": "2026-12-26T20:00:00+02:00",
        "feed_time_ms": 0,
        "planes": [],
        "summary": {"israeli": 0},
    }
    board._at = 0.0  # stale: a refresh is due
    board._error = None
    board._retry_at = 0.0
    board._legs, board._legs_at, board._legs_error = [], time.time(), None
    board._rate_limited = False
    board.registry = {}
    board._reg_mtime = 0.0

    class Routes:
        def want(self, flights):
            pass

        def get(self, flight):
            return None

    class Landings:
        def record(self, planes):
            pass

        def counts_today(self):
            return {}

        def recent(self):
            return []

    board.routes, board.landings = Routes(), Landings()
    board._refresh_lock = threading.Lock()
    board._timetable_lock = threading.Lock()

    started, release = threading.Event(), threading.Event()

    def slow_fetch():
        started.set()
        release.wait(5)
        return [], 0

    monkeypatch.setattr(feeds, "fetch_live", slow_fetch)
    monkeypatch.setattr(timetable, "summary", lambda planes, legs, now, err: {"error": None})

    refresher = threading.Thread(target=board.snapshot)
    refresher.start()
    assert started.wait(2)
    t0 = time.time()
    answer = board.snapshot()  # served the last snapshot, not queued behind the network
    assert time.time() - t0 < 1
    assert answer["fetched_at"] == "2026-12-26T20:00:00+02:00"
    release.set()
    refresher.join(5)
