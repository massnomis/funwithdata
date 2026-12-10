"""SIRI cleaning and the live row cap."""

import pandas as pd
from data_processor import JUNK_FROM_YEAR, collect_pages, sanitize_siri


def _ping(when: str, lat=32.07, lon=34.78, vehicle="1"):
    return {
        "lat": lat,
        "lon": lon,
        "bearing": 0,
        "velocity": 10,
        "recorded_at_time": when,
        "siri_ride__vehicle_ref": vehicle,
    }


def test_future_and_2030_junk_pings_are_dropped():
    now = pd.Timestamp("2026-12-10T11:00:00Z")
    out = sanitize_siri(
        [
            _ping("2026-12-10T10:59:00Z", vehicle="ok"),
            _ping("2026-12-10T11:01:00Z", vehicle="soon"),  # within the 2-minute grace
            _ping("2026-12-10T11:05:00Z", vehicle="ahead"),
            _ping("2035-12-31T11:28:18Z", vehicle="junk"),
        ],
        now=now,
    )
    assert set(out["vehicle"]) == {"ok", "soon"}


def test_2030_cutoff_holds_even_if_the_clock_is_wrong():
    """A caller passing a 2036 clock must still drop the feed's 2035 junk."""
    now = pd.Timestamp("2036-06-01T00:00:00Z")
    out = sanitize_siri([_ping("2035-12-31T11:28:18Z")], now=now)
    assert out.empty
    assert JUNK_FROM_YEAR == 2030


def test_collect_pages_stops_on_a_short_page_and_flags_a_full_run():
    def full(offset, limit):
        return [{}] * limit if offset < limit else [{}] * limit

    rows, truncated = collect_pages(full, page_size=2, max_pages=2)
    assert truncated and len(rows) == 4

    def short(offset, limit):
        return [{}] if offset == 0 else []

    rows, truncated = collect_pages(short, page_size=10, max_pages=3)
    assert not truncated and len(rows) == 1
