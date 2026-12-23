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
