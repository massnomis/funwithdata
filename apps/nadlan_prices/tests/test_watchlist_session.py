"""The watchlist belongs to the visitor's session, not a shared server file."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pro


def test_watchlist_is_per_session():
    alice, bob = {}, {}
    items = [{"town": "A", "threshold_pct": 5.0}]
    pro.watchlist_session_save(alice, items)
    assert pro.watchlist_session_items(alice) == items
    assert pro.watchlist_session_items(bob) == []


def test_watchlist_session_ignores_junk():
    assert pro.watchlist_session_items({pro.WATCHLIST_SESSION_KEY: "nope"}) == []
    assert pro.watchlist_session_items({pro.WATCHLIST_SESSION_KEY: [{"town": "A"}, 42]}) == [
        {"town": "A"}
    ]


def test_watchlist_import_accepts_own_download_and_filters():
    raw = json.dumps(
        {
            "items": [
                {"town": "A", "threshold_pct": 7.5, "baseline": {"median_ppm": 1000}},
                {"town": "Not a town", "threshold_pct": 5},
                {"town": "B", "threshold_pct": 9999},
                "junk",
            ]
        }
    ).encode()
    items = pro.watchlist_parse_import(raw, ["A", "B"])
    assert [i["town"] for i in items] == ["A", "B"]
    assert items[0]["threshold_pct"] == 7.5
    assert items[1]["threshold_pct"] == 50.0  # clamped to the UI range


def test_watchlist_import_refuses_garbage_and_oversize():
    assert pro.watchlist_parse_import(b"not json", ["A"]) is None
    assert pro.watchlist_parse_import(b'{"items": {}}', ["A"]) is None
    assert pro.watchlist_parse_import(b"x" * (pro.WATCHLIST_IMPORT_MAX_BYTES + 1), ["A"]) is None
