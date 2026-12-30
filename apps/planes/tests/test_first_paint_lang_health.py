"""First-paint last-known counts, EN/HE switcher, health/405/header hardening."""
import sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402
PAGE = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text()

def test_last_known_counts_cached_and_age_labelled():
    assert "sky-last-counts-v1" in PAGE
    assert "ageMin <= 30" in PAGE  # stale cache is discarded, not shown
    assert "Last known counts from" in PAGE and "not live yet" in PAGE
    assert 'id="kpi-age"' in PAGE
    assert "S.firstLive = true" in PAGE  # first real update replaces them

def test_timed_error_and_retry_not_indefinite_waiting():
    assert "Still no live update after 20 seconds" in PAGE
    assert "Could not load live aircraft" in PAGE
    assert PAGE.count("data-retry-live") >= 3  # two buttons + delegated handler
    assert "poll(++S.pollGen)" in PAGE

def test_language_switcher_rtl_and_persistence():
    assert 'id="lang-btn"' in PAGE and "עברית" in PAGE
    assert "document.documentElement.dir = he ? 'rtl' : 'ltr'" in PAGE
    assert "document.documentElement.lang = he ? 'he' : 'en'" in PAGE
    assert "sky-lang-v1" in PAGE and "searchParams.set('lang', 'he')" in PAGE
    assert PAGE.count("data-he=") >= 20
    assert "#map{direction:ltr}" in PAGE  # Leaflet stays LTR inside RTL page
    assert 'html[dir="rtl"] .follow-chip' in PAGE

def test_hebrew_mode_keeps_title_and_translates_first_screen():
    assert 'html[lang="he"] .he-h' not in PAGE  # the Hebrew title stays visible
    assert 'html[lang="he"] .he-l{display:none}' in PAGE
    trust = PAGE[PAGE.index('id="trust-live"'):]
    trust = trust[:trust.index("</p>")]
    assert trust.count("data-he=") == 7
    assert "עדכון אחרון" in PAGE and "ממתין לעדכון הראשון" in PAGE
    assert "updateTrust(S.lastDoc);\n    if (S.lastDoc)" in PAGE  # redrawn on toggle

def _board(snap, error=None):
    b = server.Board.__new__(server.Board)
    b._lock = threading.RLock(); b._snap = snap; b._error = error
    b._rate_limited = False; b._at = time.time() - 42 if snap else 0.0
    b.registry = {"a": {}}
    return b

def test_health_reports_feed_state_without_fetching():
    down = _board(None).health()
    assert down["status"] == "down" and down["ok"] is False and down["age_s"] is None
    snap = {"fetched_at": "2026-12-29T08:00:00+02:00", "summary": {"israeli": 3}}
    ok = _board(snap).health()
    assert ok["status"] == "ok" and ok["ok"] is True and 40 <= ok["age_s"] <= 45
    assert ok["registry"] == {"loaded": True, "entries": 1}
    degraded = _board(snap, error="boom https://upstream.example").health()
    assert degraded["status"] == "degraded"
    assert "upstream" not in str(degraded)  # no exception text leaks

def test_method_not_allowed_and_header_hardening():
    assert server.Handler.do_POST is server.Handler._method_not_allowed
    assert server.Handler.sys_version == ""
    headers = dict(server.security_headers())
    assert headers["Cross-Origin-Resource-Policy"] == "same-site"
    assert headers["X-Permitted-Cross-Domain-Policies"] == "none"
    assert "frame-ancestors https://ziondata.link" in headers["Content-Security-Policy"]
