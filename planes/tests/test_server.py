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


def test_security_headers_allow_the_hub_to_embed():
    headers = dict(server.security_headers())
    assert (
        "frame-ancestors https://ziondata.link https://www.ziondata.link"
        in headers["Content-Security-Policy"]
    )
    assert "X-Frame-Options" not in headers
    assert headers["X-Content-Type-Options"] == "nosniff"
