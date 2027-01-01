"""Sky Radar freshness wording: the snapshot age counts, and a late tile is not "Live".

app.py is a Streamlit script (not importable here), so the pure helpers are
extracted by AST and run for real, plus source checks on the wiring.
"""

import ast
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
APP = APP_PATH.read_text(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trust  # noqa: E402

TZ = ZoneInfo("Asia/Jerusalem")
NOW = datetime(2026, 12, 28, 18, 0, 0, tzinfo=TZ)


class _Schedule:
    @staticmethod
    def split_callsign(flight):
        return None


class _Adsb:
    TLV = (32.0, 34.9)

    @staticmethod
    def distance_nm(*_a):
        return 10.0


class _Israel:
    TLV = (32.0, 34.9)

    @staticmethod
    def where_text(*_a):
        return "10 km from TLV"

    @staticmethod
    def bearing_deg(*_a):
        return 0.0


def _helpers(*names):
    """Top-level app.py helpers, run for real with only what they need."""
    tree = ast.parse(APP)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names), (names, [n.name for n in nodes])
    namespace = {
        "pd": __import__("pandas"),
        "datetime": datetime,
        "TZ": TZ,
        "trust": trust,
        "schedule": _Schedule,
        "adsb": _Adsb,
        "israel": _Israel,
        "COMPASS8": ("N", "NE", "E", "SE", "S", "SW", "W", "NW"),
        "NOTABLE_SQUAWKS": {},
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(APP_PATH), "exec"), namespace)
    return {n: namespace[n] for n in names}


def test_live_help_does_not_promise_a_fixed_snapshot_age():
    # A wide view spans several 250 NM tiles, each refreshed one per quota cycle,
    # so "about 3 minutes" is false for them. The help points at the real times.
    assert "a few seconds old" not in APP
    assert "usually up to about 3 minutes old" not in APP
    assert "Last seen counts from when its" in APP
    assert "see the data time above" in APP


def test_seen_age_adds_the_snapshot_age():
    seen_text = _helpers("seen_text")["seen_text"]
    # Acceptance case: a 2 s old report inside a 140 s old tile reads ~142 s.
    assert seen_text(2, 140) == "142 s ago"
    assert seen_text("2", 140.0) == "142 s ago"
    # No snapshot age known: unchanged.
    assert seen_text(2) == "just now"
    assert seen_text(12) == "12 s ago"


def test_both_last_seen_places_add_the_snapshot_age():
    tip_text = _helpers("_val", "seen_text", "tip_text")["tip_text"]
    row = {
        "flight": "ELY001",
        "lat": 32.0,
        "lon": 34.9,
        "alt_text": "35,000 ft",
        "gs_text": "450 kt",
        "track": 0,
        "seen_pos": 2,
    }
    _, tip = tip_text(row, "", 140.0)
    assert "Last seen 142 s ago" in tip
    _, tip_fresh = tip_text(row, "", 0.0)
    assert "Last seen just now" in tip_fresh
    # Both places take the age of the row's own tile, not one view-wide value.
    assert "return seen_text(seen, tile_age(row, oldest_tile_at, time.time()))" in APP
    assert "tip_text(r, snapshot_clock, tile_age(r, oldest_tile_at, time.time()))" in APP


def test_tile_age_is_the_records_own_tile_and_falls_back_to_the_oldest():
    tile_age = _helpers("tile_age")["tile_age"]
    now_ts = NOW.timestamp()
    # A record stamped with its own tile's fetch time counts from that time.
    assert tile_age({"tile_fetched_at": now_ts - 400}, now_ts - 30, now_ts) == 400
    # No stamp (core path, or a column left empty by pandas): the view's oldest tile.
    assert tile_age({"tile_fetched_at": None}, now_ts - 30, now_ts) == 30
    assert tile_age({"tile_fetched_at": float("nan")}, now_ts - 30, now_ts) == 30
    assert tile_age({}, now_ts - 30, now_ts) == 30
    # Nothing known at all: no added age.
    assert tile_age({}, None, now_ts) == 0.0


def test_mixed_age_tiles_each_read_their_own_last_seen():
    helpers = _helpers("_val", "seen_text", "tile_age", "tip_text")
    tip_text, tile_age = helpers["tip_text"], helpers["tile_age"]
    now_ts = NOW.timestamp()
    oldest_tile_at, newest_tile_at = now_ts - 400, now_ts - 30
    base = {"lat": 32.0, "lon": 34.9, "alt_text": "1 ft", "gs_text": "1 kt", "track": 0,
            "seen_pos": 2}
    fresh = {**base, "flight": "FRESH", "tile_fetched_at": newest_tile_at}
    old = {**base, "flight": "OLD", "tile_fetched_at": oldest_tile_at}
    _, fresh_tip = tip_text(fresh, "", tile_age(fresh, oldest_tile_at, now_ts))
    _, old_tip = tip_text(old, "", tile_age(old, oldest_tile_at, now_ts))
    assert "Last seen 32 s ago" in fresh_tip
    assert "Last seen 402 s ago" in old_tip


def test_140s_snapshot_reads_142s_with_no_stale_warning():
    seen_text = _helpers("seen_text")["seen_text"]
    assert seen_text(2, 140) == "142 s ago"
    strip = trust.trust_strip_html(
        NOW, NOW.timestamp() - 140, None, False, 250, NOW.timestamp() - 140
    )
    assert "Stale" not in strip
    assert "older than" not in strip


def test_160s_old_tile_is_delayed_and_never_live():
    live_status = _helpers("live_delayed", "live_status")["live_status"]
    now_ts = NOW.timestamp()
    dot, state = live_status(
        {
            "fetched_at": now_ts - 160,
            "oldest_fetched_at": now_ts - 160,
            "cells_live": 13,
            "cells_total": 13,
            "stale_cells": 13,
        },
        False,
        now_ts,
        "18:00:00",
    )
    assert "Delayed — last good data" in state
    assert "Live" not in state
    assert "fr-dot down" in dot
    assert "oldest tile" in state
    # Fresh tile still says Live with the green dot.
    dot_ok, state_ok = live_status(
        {
            "fetched_at": now_ts - 30,
            "oldest_fetched_at": now_ts - 30,
            "cells_live": 13,
            "cells_total": 13,
            "stale_cells": 0,
        },
        False,
        now_ts,
        "18:00:00",
    )
    assert state_ok.startswith("Live · 13/13 live tiles")
    assert "down" not in dot_ok


def test_wide_view_with_one_fresh_and_one_old_tile_is_live_and_reports_the_old_tile():
    live_status = _helpers("live_delayed", "live_status")["live_status"]
    now_ts = NOW.timestamp()
    dot, state = live_status(
        {
            "fetched_at": now_ts - 30,  # newest tile: fresh
            "oldest_fetched_at": now_ts - 400,  # one cell is permanently late
            "cells_live": 2,
            "cells_total": 2,
            "stale_cells": 1,
        },
        False,
        now_ts,
        "18:00:00",
    )
    # The page is Live (newest tile decides), the late cell is still reported.
    assert state.startswith("Live · 2/2 live tiles")
    assert "Delayed" not in state
    assert "down" not in dot
    assert "1 tiles over 2½ min old" in state
    assert "oldest tile" in state


def test_late_tiles_drop_the_live_badge_and_fresh_ones_keep_it():
    live_delayed = _helpers("live_delayed")["live_delayed"]
    now_ts = NOW.timestamp()
    assert live_delayed({"oldest_fetched_at": now_ts - 140}, now_ts) is False
    assert live_delayed({"oldest_fetched_at": now_ts - 160}, now_ts) is True
    assert live_delayed({}, now_ts) is False
    # Page-level Delayed follows the newest tile: one fresh tile keeps it Live.
    assert live_delayed({"fetched_at": now_ts - 30, "oldest_fetched_at": now_ts - 400}, now_ts) is False
    assert live_delayed({"fetched_at": now_ts - 160, "oldest_fetched_at": now_ts - 400}, now_ts) is True
    # The card tag is gated on the delayed flag, and the page passes it down.
    assert "elif delayed:" in APP
    assert "israeli_flights(listed if query else df, live_delayed(live, time.time()))" in APP


def test_160s_strip_is_stale_at_the_aligned_threshold():
    assert trust.LIVE_STALE_S == 150
    strip = trust.trust_strip_html(
        NOW, NOW.timestamp() - 160, None, False, 250, NOW.timestamp() - 160
    )
    assert "Stale" in strip
    assert "older than 150 s" in strip
    assert "last good copy" in strip
