"""A frozen upstream feed must age honestly, never be re-stamped fresh.

Regression for 2026-12-29: feed_time_ms frozen ~6 min while /api/live
reported stale:false, feed.state ok and an advancing last_good, because
each re-fetch of the unchanged upstream document set fetched_at=now and
cleared the error. Fake docs only; no live outside APIs.
"""
import sys, threading, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feeds, server, timetable  # noqa: E402
PAGE = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text()
PLANE = {"on_ground": False, "alt": 10000, "flight": "", "israeli": True, "dist_tlv": 10}

def _board(monkeypatch, docs):
    """Board serving fake (records, feed_time_ms) docs in order."""
    b = server.Board.__new__(server.Board)
    b._lock = threading.RLock(); b._refresh_lock = threading.Lock()
    b._timetable_lock = threading.Lock()
    b._snap = None; b._at = 0.0; b._error = None; b._retry_at = 0.0
    b._legs, b._legs_at, b._legs_error = [], time.time(), None
    b._rate_limited = False; b.registry = {}; b._reg_mtime = 0.0
    b.records = []
    class Routes:
        def want(self, flights): pass
        def get(self, flight): return None
    class Landings:
        def record(self, planes): b.records.append(len(planes))
        def counts_today(self): return {"all": 0}
        def recent(self): return []
    b.routes, b.landings = Routes(), Landings()
    it = iter(docs)
    monkeypatch.setattr(feeds, "fetch_live", lambda: next(it))
    monkeypatch.setattr(feeds, "normalize", lambda a, registry: dict(PLANE))
    monkeypatch.setattr(server.israel, "summarize",
                        lambda planes: {"israeli": len(planes), "total": len(planes)})
    monkeypatch.setattr(timetable, "summary", lambda planes, legs, now, err: {"error": None})
    return b

def _iso(ms):
    return datetime.fromtimestamp(ms / 1000, server.TZ).isoformat(timespec="seconds")

def test_frozen_feed_is_stale_delayed_and_last_good_does_not_advance(monkeypatch):
    frozen_ms = int((time.time() - 600) * 1000)  # positions ~10 min old
    b = _board(monkeypatch, [([{}], frozen_ms), ([{}], frozen_ms)])
    first = b.snapshot()
    assert first["stale"] is True
    assert first["feed"]["state"] == "delayed" and first["feed"]["stale"] is True
    assert first["feed"]["age_s"] >= 599
    assert first["feed"]["last_good"] == _iso(frozen_ms)
    assert first["fetched_at"] == _iso(frozen_ms)  # not re-stamped to now
    b._at = 0.0  # next poll re-fetches the same unchanged document
    second = b.snapshot()
    assert second["feed"]["last_good"] == first["feed"]["last_good"]
    assert second["fetched_at"] == first["fetched_at"]
    assert second["stale"] is True and second["feed"]["state"] == "delayed"
    assert len(b.records) == 1  # unchanged doc is not re-recorded

def test_fresh_feed_is_not_stale(monkeypatch):
    now_ms = int(time.time() * 1000)
    b = _board(monkeypatch, [([{}], now_ms)])
    doc = b.snapshot()
    assert doc["stale"] is False and doc["feed"]["state"] == "ok"
    assert doc["feed"]["age_s"] <= 2 and doc["feed"]["last_good"] == _iso(now_ms)

def test_stale_threshold_boundary(monkeypatch):
    b = _board(monkeypatch, [])
    # The source publishes about every 160-180 s, and local traffic
    # churns inside that age (2026-12-31: aircraft missing at
    # 165-200 s while stale read false). Past 150 s the reader is
    # told stale/delayed, even though the collector is healthy.
    for age_s, state in [(59, "ok"), (149, "ok"), (200, "delayed"), (301, "delayed")]:
        ms = int((time.time() - age_s) * 1000)
        b._snap = {"fetched_at": _iso(ms), "feed_time_ms": ms,
                   "planes": [], "summary": {"israeli": 1}}
        feed = b._feed_state(b._snap)
        assert feed["state"] == state and feed["stale"] is (age_s > 150)
        assert feed["age_s"] in (age_s, age_s + 1)  # the age is still shown

def test_health_ok_at_reader_stale_age_but_degraded_when_broken(monkeypatch):
    # 200 s: stale for the reader, normal end of a quota cycle, so
    # health must not flap. 400 s: a missed slot, health degrades.
    for age_s, status in [(200, "ok"), (400, "degraded")]:
        ms = int((time.time() - age_s) * 1000)
        b = _board(monkeypatch, [([{}], ms)])
        doc = b.snapshot()
        assert doc["stale"] is True and doc["feed"]["state"] == "delayed"
        health = b.health()
        assert health["status"] == status and health["ok"] is (status == "ok")
        assert health["feed_state"] == "delayed"

def test_older_document_does_not_replace_newer(monkeypatch):
    now_ms = int(time.time() * 1000)
    b = _board(monkeypatch, [([{}], now_ms), ([{}], now_ms - 600_000)])
    assert b.snapshot()["feed_time_ms"] == now_ms
    b._at = 0.0
    doc = b.snapshot()
    assert doc["feed_time_ms"] == now_ms and doc["stale"] is False

def test_health_degraded_on_frozen_feed(monkeypatch):
    frozen_ms = int((time.time() - 600) * 1000)
    b = _board(monkeypatch, [([{}], frozen_ms)])
    b.snapshot()
    health = b.health()
    assert health["status"] == "degraded" and health["ok"] is False
    assert health["feed_state"] == "delayed" and health["age_s"] >= 599
    assert health["last_good"] == _iso(frozen_ms)

def test_page_ages_from_feed_time_and_never_caches_stale_as_live():
    assert "d.feed_time_ms || Date.parse(d.fetched_at)" in PAGE
    assert "!feedDown(d) && !d.stale" in PAGE

def test_page_copy_matches_the_real_publish_cadence():
    assert "const STALE_AFTER_S = 150;" in PAGE
    assert "age > STALE_AFTER_S" in PAGE and "age > 60" not in PAGE
    for claim in ("Updates every 10 seconds", "refreshed every 10 seconds",
                  "fetched every 10 seconds", "every 10 s;", "מתעדכן כל 10 שניות",
                  "ישראל, כל 10 שניות", "data is fresh", "הנתונים טריים"):
        assert claim not in PAGE, claim
    assert "new positions arrive every few minutes" in PAGE
    assert "מיקומים חדשים מגיעים כל כמה דקות" in PAGE
