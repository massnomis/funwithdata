"""Live freshness: adaptive look-back, active/tail counts, honest wording.

Measured 2026-12-24 evening: the feed's newest ping was seconds old and a
typical vehicle's latest report about 1.5-2.5 min old, with occasional
multi-minute stalls. These tests pin the behaviour that follows from that:
a 10-minute default window, widening only when empty or stale, headline
figures from active vehicles only, and no claim that the feed is normally
15-20 minutes late.
"""

import pandas as pd
import pytest
from config import COUNTRY_LOOKBACK_MIN, DEFAULT_LOOKBACK_MIN
from data_processor import live_age_stats, newest_ping_age_s, next_lookback_min
from modes import live_traffic

NOW = pd.Timestamp("2026-12-24 21:40:00", tz="UTC")


def _buses(ages_s):
    return pd.DataFrame({"recorded_at_time": [NOW - pd.Timedelta(seconds=a) for a in ages_s]})


def test_default_lookback_is_ten_minutes():
    assert DEFAULT_LOOKBACK_MIN == 10
    assert COUNTRY_LOOKBACK_MIN == 10


@pytest.mark.parametrize(
    ("current", "newest_age_s", "expected"),
    [
        (10, 30, None),  # fresh feed: stay
        (10, 5 * 60, None),  # exactly at the stale limit: stay
        (10, 5 * 60 + 1, 20),  # newest ping stale: widen
        (20, 18 * 60, 30),
        (30, 18 * 60, None),  # widest already: stay and say so
        (10, None, 20),  # empty window: widen
        (20, None, 30),
        (30, None, None),
        (20, 60, None),  # a wider choice with a fresh feed stays put
    ],
)
def test_adaptive_widen_decision(current, newest_age_s, expected):
    assert next_lookback_min(current, newest_age_s) == expected


def test_newest_ping_age():
    assert newest_ping_age_s(_buses([600, 45, 120]), NOW) == 45
    assert newest_ping_age_s(pd.DataFrame(), NOW) is None
    assert newest_ping_age_s(_buses([]), NOW) is None


def test_active_tail_older_split_and_typical_age():
    # Active: 30 s, 2 min, 5 min (boundary). Tail: 7 min, 10 min (boundary).
    # Older: 15 min. Typical age is the active median, not the whole fleet's.
    stats = live_age_stats(_buses([30, 120, 300, 420, 600, 900]), NOW)
    assert (stats.active, stats.tail, stats.older) == (3, 2, 1)
    assert stats.typical_age_s == 120
    assert stats.newest_age_s == 30


def test_typical_age_ignores_the_old_tail():
    # A 20-minute window full of long-silent vehicles must not drag the
    # "typically" age up: only the two active vehicles count.
    stats = live_age_stats(_buses([60, 180] + [19 * 60] * 20), NOW)
    assert stats.active == 2
    assert stats.older == 20
    assert stats.typical_age_s == 120


def test_age_stats_empty():
    stats = live_age_stats(pd.DataFrame(), NOW)
    assert (stats.active, stats.tail, stats.older) == (0, 0, 0)
    assert stats.typical_age_s is None and stats.newest_age_s is None


def test_freshness_line_counts_tail_separately_and_says_widened():
    fetched = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    newest = pd.Timestamp("2026-12-24 19:39:30", tz="UTC")  # 30 s old
    line = live_traffic.freshness_line(
        fetched,
        newest,
        20,
        paused=False,
        typical_age_s=150,
        tail_n=12,
        older_n=3,
        widened=True,
    )
    assert "typically 2 min ago" in line
    assert "+12 not heard from in 5–10 min" in line
    assert "+3 not heard from in over 10 min" in line
    assert "last 20 min (widened automatically)" in line
    assert "15–20" not in line


def test_freshness_line_flags_future_dated_newest_report():
    # sanitize_siri allows up to 2 min of feed-clock skew, so the newest
    # report can be timestamped after the query-start check stamp. The
    # line must say so, not clip it to "0 s ago" beside an earlier
    # checked time.
    fetched = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    newest = pd.Timestamp("2026-12-24 19:41:30", tz="UTC")  # 21:41:30 Israel
    line = live_traffic.freshness_line(fetched, newest, 10, paused=False)
    assert "Positions reported up to 21:41:30 Israel time" in line
    assert "newest report timestamped 1 min in the future - feed clock ahead" in line
    assert "0 s ago" not in line
    assert "checked 21:40:00" in line


def test_freshness_line_future_flag_keeps_typical_age():
    fetched = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    newest = fetched + pd.Timedelta(seconds=20)
    line = live_traffic.freshness_line(
        fetched, newest, 10, paused=True, typical_age_s=150
    )
    assert "timestamped 20 s in the future" in line
    assert "typically 2 min ago" in line


def test_freshness_line_checked_never_earlier_without_the_flag():
    # One snapshot, one clock: either checked is at/after the newest
    # report and the age reads as time ago, or the future flag is shown.
    fetched = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    for age_s in (-90, -20, 0, 30, 600):
        newest = fetched - pd.Timedelta(seconds=age_s)
        line = live_traffic.freshness_line(fetched, newest, 10, paused=False)
        assert ("in the future" in line) is (age_s < 0), (age_s, line)
        if age_s >= 0:
            assert "ago)" in line or "ago," in line


def test_stale_banner_states_the_measured_age():
    fetched = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    # Area scope: only the area's newest report is claimed, never the feed.
    text = live_traffic.stale_banner_text(18 * 60, fetched, 30)
    assert "newest report in this area is 18 min ago" in text
    assert "stalled" not in text and "feed" not in text
    assert "checked 21:40:00" in text
    assert "last 30 minutes" in text
    assert "15–20" not in text and "normally" not in text
    # Country-wide scope may call the feed itself stalled.
    country = live_traffic.stale_banner_text(18 * 60, fetched, 30, country_wide=True)
    assert "feed looks stalled: its newest report is 18 min ago" in country


def test_single_page_fetch_stamps_query_start(monkeypatch):
    """One 15,000-row page (area too), window fixed once, fetched_at = start."""
    import ui_components
    from data_processor import LIVE_PAGE_LIMIT, haversine_bbox

    start = pd.Timestamp("2026-12-24 21:40:00", tz="Asia/Jerusalem")
    calls = []

    class FakeClient:
        def get(self, path, params):
            calls.append((path, dict(params)))
            return [
                {
                    "lat": 32.08,
                    "lon": 34.78,
                    "bearing": 0,
                    "velocity": 10,
                    "recorded_at_time": "2026-12-24T19:39:30Z",
                    "siri_ride__vehicle_ref": "1",
                    "siri_route__line_ref": 123,
                }
            ] * LIVE_PAGE_LIMIT

    monkeypatch.setattr(ui_components, "get_client", lambda: FakeClient())
    monkeypatch.setattr(ui_components, "israel_now", lambda: start)
    monkeypatch.setattr(ui_components, "get_routes", lambda: pd.DataFrame())
    monkeypatch.setattr(ui_components, "publish", lambda *a: None)

    pings, fetched_at, truncated = ui_components._fetch_live(
        haversine_bbox(32.0853, 34.7818, 4.0), 10
    )
    assert len(calls) == 1  # no sequential paging
    _path, params = calls[0]
    assert params["limit"] == LIVE_PAGE_LIMIT == 15000
    assert params["order_by"] == "recorded_at_time desc"  # capped page keeps newest
    assert "offset" not in params
    assert params["recorded_at_time_to"] == start.isoformat()
    assert params["recorded_at_time_from"] == (start - pd.Timedelta(minutes=10)).isoformat()
    assert fetched_at == start  # stamped at query start, not on return
    assert truncated  # a full page means the oldest reports were cut off
    assert not pings.empty


def test_fetch_line_pings_adaptive_widens_until_fresh(monkeypatch):
    """The loop itself: empty, then stale, then fresh — 10, 20, 30 minutes."""
    import ui_components

    now = NOW.tz_convert("Asia/Jerusalem")
    by_lookback = {
        10: pd.DataFrame({"recorded_at_time": pd.Series(dtype="datetime64[ns, UTC]")}),
        20: _buses([18 * 60]),  # newest report on the line 18 min old: widen
        30: _buses([45]),  # fresh: stop
    }
    calls = []

    def fake_fetch(line_refs, lookback_min=10):
        calls.append((line_refs, lookback_min))
        return by_lookback[lookback_min]

    monkeypatch.setattr(ui_components, "fetch_line_pings", fake_fetch)
    monkeypatch.setattr(ui_components, "israel_now", lambda: now)
    pings, used, age_s = ui_components.fetch_line_pings_adaptive((123, 456), 10)
    assert calls == [((123, 456), 10), ((123, 456), 20), ((123, 456), 30)]
    assert used == 30
    assert age_s == 45
    assert len(pings) == 1


def test_fetch_line_pings_adaptive_stays_when_fresh_and_stops_at_widest(monkeypatch):
    import ui_components

    now = NOW.tz_convert("Asia/Jerusalem")
    calls = []

    def fresh(line_refs, lookback_min=10):
        calls.append(lookback_min)
        return _buses([60])

    monkeypatch.setattr(ui_components, "fetch_line_pings", fresh)
    monkeypatch.setattr(ui_components, "israel_now", lambda: now)
    _pings, used, age_s = ui_components.fetch_line_pings_adaptive((123,), 10)
    assert calls == [10] and used == 10 and age_s == 60

    calls.clear()

    def empty(line_refs, lookback_min=10):
        calls.append(lookback_min)
        return pd.DataFrame({"recorded_at_time": pd.Series(dtype="datetime64[ns, UTC]")})

    monkeypatch.setattr(ui_components, "fetch_line_pings", empty)
    pings, used, age_s = ui_components.fetch_line_pings_adaptive((123,), 10)
    assert calls == [10, 20, 30]  # widest reached: no further widening
    assert used == 30 and age_s is None and pings.empty
