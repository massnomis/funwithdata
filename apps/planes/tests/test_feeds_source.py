"""B6 planes seam: file/shadow/core dispatch in feeds.fetch_live."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import feeds  # noqa: E402


class FakeCore:
    def __init__(self, mode, records=None, exc=None):
        self._mode = mode
        self.records = records or [{"hex": "core1", "lat": 31.9, "lon": 34.9}]
        self.exc = exc
        self.shadow_calls = []

    def source_mode(self):
        return self._mode

    def fetch_live(self, lat, lon, radius_nm):
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(records=self.records, source_time=time.time() - 60)

    def shadow_compare_live(self, lat, lon, radius_nm, records):
        self.shadow_calls.append(records)


def _legacy(monkeypatch, records):
    calls = []

    def nearby(lat, lon, radius_nm):
        calls.append((lat, lon, radius_nm))
        return records

    monkeypatch.setattr(feeds.adsb, "nearby", nearby)
    return calls


def test_file_mode_never_calls_core(monkeypatch):
    core = FakeCore("file", exc=AssertionError("core must not be called"))
    monkeypatch.setattr(feeds, "aircraft_core", core)
    calls = _legacy(monkeypatch, [{"hex": "legacy"}])
    records, feed_ms = feeds.fetch_live()
    assert [r["hex"] for r in records] == ["legacy"] and feed_ms is not None
    assert len(calls) == 1 and core.shadow_calls == []


def test_core_mode_serves_core_without_spending_quota(monkeypatch):
    monkeypatch.setattr(feeds, "aircraft_core", FakeCore("core"))
    calls = _legacy(monkeypatch, [{"hex": "legacy"}])
    records, feed_ms = feeds.fetch_live()
    assert [r["hex"] for r in records] == ["core1"]
    assert calls == []  # no adsb.lol call, no quota spent
    assert abs(feed_ms / 1000 - (time.time() - 60)) < 5  # core source_time, honest age


def test_core_rejection_falls_back_to_legacy(monkeypatch):
    monkeypatch.setattr(feeds, "aircraft_core", FakeCore("core", exc=ValueError("partial")))
    calls = _legacy(monkeypatch, [{"hex": "legacy"}])
    records, _ = feeds.fetch_live()
    assert [r["hex"] for r in records] == ["legacy"] and len(calls) == 1


def test_core_rejection_and_paced_legacy_keeps_snapshot_contract(monkeypatch):
    monkeypatch.setattr(feeds, "aircraft_core", FakeCore("core", exc=ValueError("stale")))
    _legacy(monkeypatch, None)  # quota pacing says wait
    assert feeds.fetch_live() == (None, None)


def test_shadow_serves_legacy_and_compares(monkeypatch):
    core = FakeCore("shadow")
    monkeypatch.setattr(feeds, "aircraft_core", core)
    _legacy(monkeypatch, [{"hex": "legacy"}])
    records, _ = feeds.fetch_live()
    assert [r["hex"] for r in records] == ["legacy"]
    assert core.shadow_calls == [[{"hex": "legacy"}]]
