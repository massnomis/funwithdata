"""Shared status snapshot: TTL, stale labelling, backoff, bounded retry.

All network access is faked; no live endpoint is contacted.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve  # noqa: E402

TZ = ZoneInfo("Asia/Jerusalem")
ROOT = Path(__file__).resolve().parents[1]


class _Resp:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


class _Opener:
    """Plays back a script of responses/exceptions, recording timeouts."""

    def __init__(self, script):
        self.script = list(script)
        self.timeouts = []

    def open(self, req, timeout=None):
        self.timeouts.append(timeout)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _no_sleep(monkeypatch):
    monkeypatch.setattr(serve.time, "sleep", lambda _s: None)


def _slot(data=None, age=0.0, **kw):
    slot = {"at": time.time() - age, "data": data, "refreshing": False,
            "failures": 0, "next_attempt": 0.0}
    slot.update(kw)
    return slot


def test_fetch_json_retries_once_on_transient_failure(monkeypatch):
    _no_sleep(monkeypatch)
    opener = _Opener([TimeoutError(), _Resp(200, b'{"ok": true}')])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve._fetch_json("https://example.invalid/x") == {"ok": True}
    assert opener.timeouts == [serve.FETCH_TIMEOUT_S] * 2


def test_fetch_json_retries_5xx_but_not_4xx_or_bad_json(monkeypatch):
    _no_sleep(monkeypatch)
    opener = _Opener([_Resp(503), _Resp(200, b'{"a": 1}')])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve._fetch_json("https://example.invalid/x") == {"a": 1}

    opener = _Opener([_Resp(404)])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve._fetch_json("https://example.invalid/x") is None
    assert len(opener.timeouts) == 1

    opener = _Opener([_Resp(200, b"not json")])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve._fetch_json("https://example.invalid/x") is None
    assert len(opener.timeouts) == 1


def test_fetch_json_gives_up_after_bounded_attempts(monkeypatch):
    _no_sleep(monkeypatch)
    opener = _Opener([TimeoutError(), TimeoutError(), _Resp(200)])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve._fetch_json("https://example.invalid/x") is None
    assert len(opener.timeouts) == serve.FETCH_ATTEMPTS == 2


def test_probe_retries_network_error_but_not_http_answer(monkeypatch):
    _no_sleep(monkeypatch)
    site = {"id": "x", "url": "https://example.invalid/"}
    opener = _Opener([ConnectionError(), _Resp(200)])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve.probe(site)["state"] == "up"
    assert len(opener.timeouts) == 2

    opener = _Opener([_Resp(500)])
    monkeypatch.setattr(serve, "_OPENER", opener)
    assert serve.probe(site)["state"] == "down"
    assert len(opener.timeouts) == 1


def test_stale_limit_is_published_with_the_age():
    now = datetime(2026, 12, 29, 12, 0, tzinfo=TZ)
    doc = {"archive_retrieved": (now - timedelta(days=20)).isoformat(),
           "deals_through": "2026-12-01"}
    got = serve.interpret_data(doc, now)
    assert got["data_stale"] is False
    assert got["data_stale_after_s"] == 30 * 86400
    assert got["data_age_s"] <= got["data_stale_after_s"]

    doc["archive_retrieved"] = (now - timedelta(days=31)).isoformat()
    got = serve.interpret_data(doc, now)
    assert got["data_stale"] is True
    assert got["data_age_s"] > got["data_stale_after_s"]


def test_fresh_snapshot_is_labelled_with_its_age(monkeypatch):
    data = {"checked": "2026-12-29T12:00:00+02:00", "sites": {}}
    monkeypatch.setitem(serve._cache, "public", _slot(data, age=5))
    got = serve.status()
    assert got["snapshot_stale"] is False
    assert 4 <= got["snapshot_age_s"] <= 6
    assert got["snapshot_ttl_s"] == int(serve.TTL)
    got["sites"]["mutated"] = {}
    assert data["sites"] == {}  # callers get a copy, never the cache itself


def test_expired_snapshot_is_stale_and_refreshes_once(monkeypatch):
    data = {"checked": "2026-12-29T12:00:00+02:00", "sites": {}}
    slot = _slot(data, age=serve.TTL + 60)
    monkeypatch.setitem(serve._cache, "public", slot)
    started = []

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=None):
            started.append(args)

        def start(self):
            pass

    monkeypatch.setattr(serve.threading, "Thread", FakeThread)
    got = serve.status()
    assert got["snapshot_stale"] is True
    assert got["snapshot_age_s"] >= serve.TTL + 59
    assert got["snapshot_refreshing"] is True
    assert len(started) == 1
    serve.status()  # already refreshing: no second probe round
    assert len(started) == 1


def test_backoff_stops_reprobing_after_a_failed_refresh(monkeypatch):
    data = {"checked": "2026-12-29T12:00:00+02:00", "sites": {}}
    slot = _slot(data, age=3600, failures=2, next_attempt=time.time() + 120)
    monkeypatch.setitem(serve._cache, "public", slot)
    monkeypatch.setattr(
        serve.threading, "Thread",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not refresh")),
    )
    got = serve.status()
    assert got["snapshot_stale"] is True  # last good, honestly labelled
    assert got["snapshot_refreshing"] is False
    assert got["checked"] == data["checked"]


def test_failed_refresh_keeps_last_good_and_backs_off(monkeypatch):
    data = {"checked": "2026-12-29T12:00:00+02:00", "sites": {}}
    slot = _slot(data, age=3600)
    monkeypatch.setitem(serve._cache, "public", slot)
    monkeypatch.setattr(serve, "load_config", lambda private=False: (_ for _ in ()).throw(RuntimeError("boom")))
    before = time.time()
    serve._refresh("public", False, slot)
    assert slot["data"] is data
    assert slot["failures"] == 1
    assert before + serve.REFRESH_BACKOFF_BASE_S <= slot["next_attempt"]
    assert slot["next_attempt"] <= time.time() + serve.REFRESH_BACKOFF_MAX_S
    assert slot["refreshing"] is False


def test_cold_cache_is_honest_unknown(monkeypatch):
    monkeypatch.setitem(serve._cache, "public", _slot(None, refreshing=True))
    monkeypatch.setattr(serve, "load_config",
                        lambda private=False: {"groups": [], "sites": [{"id": "a"}]})
    got = serve.status()
    assert got["snapshot_age_s"] is None
    assert got["snapshot_stale"] is True
    assert got["sites"]["a"]["state"] == "unknown"


def test_page_only_claims_on_schedule_within_a_known_limit():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "data_stale_after_s" in page
    assert "withinLimit" in page
    assert "snapshot_stale" in page
    assert "older data" in page
    # The old blanket claim (any age over a day reads "on schedule") is gone.
    assert "data_age_s >= 86400 ? ', on schedule'" not in page
