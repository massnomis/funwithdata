"""Feed health states: quiet area vs stale reports vs feed failure.

Fake data only, no network. A successful-but-empty answer must not blame
the feed; a failure must say what kind it was and when the feed last
worked in this session.
"""

import pandas as pd
from api_client import StrideAPIError, StrideServerError, StrideTimeoutError
from modes import live_traffic

CHECKED = pd.Timestamp("2026-12-29 09:15:30", tz="Asia/Jerusalem")
LAST_OK = pd.Timestamp("2026-12-29 09:14:00", tz="Asia/Jerusalem")


def test_quiet_area_says_feed_answered_not_feed_failure():
    text = live_traffic.empty_feed_text(30, CHECKED)
    assert "No vehicles have reported in this area in the last 30 minutes" in text
    assert "The feed answered at 09:15:30" in text
    assert "not a feed failure" in text
    assert "having trouble" not in text


def test_quiet_at_night_and_shabbat_keep_their_reasons():
    night = live_traffic.empty_feed_text(
        30, pd.Timestamp("2026-12-29 01:30", tz="Asia/Jerusalem")
    )
    assert "late at night" in night and "feed answered" in night
    shabbat = live_traffic.empty_feed_text(
        30, pd.Timestamp("2026-12-26 11:00", tz="Asia/Jerusalem")
    )
    assert "Shabbat" in shabbat and "feed answered" in shabbat


def test_failed_feed_names_kind_and_last_success():
    timeout = live_traffic.feed_failed_text(
        StrideTimeoutError("x timed out"), CHECKED, LAST_OK
    )
    assert "didn't answer in time" in timeout
    assert "Checked at 09:15:30" in timeout
    assert "Last successful check was 09:14:00" in timeout
    assert "not shown as current" in timeout
    assert "tries again every 15 seconds" in timeout

    server = live_traffic.feed_failed_text(
        StrideServerError("x: 503"), CHECKED, LAST_OK, paused=True
    )
    assert "returning errors" in server
    assert "tries again" not in server  # auto-updates paused


def test_failed_feed_without_any_success_says_so():
    text = live_traffic.feed_failed_text(StrideAPIError("x failed"), CHECKED)
    assert "isn't answering" in text
    assert "No successful check yet in this session" in text
    assert "Last successful" not in text


def test_failure_banner_shows_remembered_last_success(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def boom(*_args):
        raise StrideTimeoutError("siri_vehicle_locations/list timed out")

    monkeypatch.setattr(live_traffic, "fetch_live_pings", boom)
    monkeypatch.setattr(live_traffic, "my_location", lambda: None)

    def script():
        from config import PLACES
        from modes import live_traffic as lt

        lt._live_body(PLACES["Tel Aviv-Yafo"], 10)

    at = AppTest.from_function(script, default_timeout=30)
    at.session_state["_live_last_success_at"] = LAST_OK.isoformat()
    at.run()
    assert not at.exception
    assert any(
        "didn't answer in time" in w.value
        and "Last successful check was 09:14:00" in w.value
        for w in at.warning
    )


def test_stale_success_is_not_a_failure_message():
    # Stale-but-answered keeps its own banner, distinct from failure text.
    stale = live_traffic.stale_banner_text(18 * 60, CHECKED, 30)
    assert "newest report in this area is 18 min ago" in stale
    assert "no vehicles are shown" not in stale
