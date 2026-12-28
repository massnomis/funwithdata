"""B6 Sky Radar seam: LiveFeed dispatch and the world document fallback."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import adsb  # noqa: E402
import world_feed  # noqa: E402


class FakeCore:
    def __init__(self, mode, records=None, exc=None, world=None, world_exc=None):
        self._mode = mode
        self.records = records or [{"hex": "core1", "lat": 31.9, "lon": 34.9}]
        self.exc = exc
        self.world = world
        self.world_exc = world_exc
        self.shadow_live = []
        self.shadow_world = []

    def source_mode(self):
        return self._mode

    def fetch_live(self, lat, lon, radius_nm):
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(records=self.records, source_time=time.time() - 30)

    def fetch_world(self):
        if self.world_exc is not None:
            raise self.world_exc
        return self.world

    def world_cache_fresh(self):
        return self.world is not None

    def shadow_compare_live(self, lat, lon, radius_nm, records):
        self.shadow_live.append(records)

    def shadow_compare_world(self, records, fetched_at):
        self.shadow_world.append((records, fetched_at))


def _legacy_feed(monkeypatch, records=None):
    feed = adsb.LiveFeed()
    monkeypatch.setattr(
        feed,
        "_within_legacy",
        lambda lat, lon, r: (records or [{"hex": "legacy"}], {"cells_live": 1, "cells_total": 1}),
    )
    return feed


def test_file_mode_never_calls_core(monkeypatch):
    monkeypatch.setattr(adsb, "aircraft_core", FakeCore("file", exc=AssertionError("no core")))
    records, _info = _legacy_feed(monkeypatch).within(31.5, 34.9, 250)
    assert [r["hex"] for r in records] == ["legacy"]


def test_core_mode_serves_core_with_honest_info(monkeypatch):
    monkeypatch.setattr(adsb, "aircraft_core", FakeCore("core"))
    feed = adsb.LiveFeed()
    monkeypatch.setattr(
        feed,
        "_within_legacy",
        lambda *a: (_ for _ in ()).throw(AssertionError("legacy must not run")),
    )
    records, info = feed.within(31.5, 34.9, 250)
    assert [r["hex"] for r in records] == ["core1"]
    assert info["cells_live"] == info["cells_total"] == 1
    assert info["stale_cells"] == 0
    assert abs(info["oldest_fetched_at"] - (time.time() - 30)) < 5


def test_core_rejection_falls_back_to_tiles(monkeypatch):
    monkeypatch.setattr(adsb, "aircraft_core", FakeCore("core", exc=ValueError("partial")))
    records, _info = _legacy_feed(monkeypatch).within(31.5, 34.9, 500)
    assert [r["hex"] for r in records] == ["legacy"]


def test_shadow_serves_legacy_and_compares(monkeypatch):
    core = FakeCore("shadow")
    monkeypatch.setattr(adsb, "aircraft_core", core)
    records, _info = _legacy_feed(monkeypatch).within(31.5, 34.9, 250)
    assert [r["hex"] for r in records] == ["legacy"]
    assert core.shadow_live == [[{"hex": "legacy"}]]


def _write_world(tmp_path, fetched_at="2026-12-28T09:24:39+00:00"):
    path = tmp_path / "world_aircraft.json"
    doc = {
        "source": "OpenSky Network",
        "fetched_at": fetched_at,
        "feed_time": 1,
        "fields": world_feed.FIELDS,
        "aircraft": [["abc123", "ELY1", 31.9, 34.9, 10000, 250, 90, "Israel"]],
    }
    path.write_text(json.dumps(doc))
    return path, doc


def test_world_partial_core_falls_back_to_file(tmp_path, monkeypatch):
    path, doc = _write_world(tmp_path)
    core = FakeCore("core", world_exc=ValueError("status is partial"))
    monkeypatch.setattr(world_feed, "aircraft_core", core)
    monkeypatch.setattr(world_feed, "refresh_in_background", lambda log=print: None)
    records, fetched_at = world_feed.load(path)
    assert records[0]["hex"] == "abc123" and fetched_at == doc["fetched_at"]
    assert json.loads(world_feed.document_bytes(path)) == doc


def test_world_core_newer_serves_and_older_is_rejected(tmp_path, monkeypatch):
    path, _doc = _write_world(tmp_path)
    monkeypatch.setattr(world_feed, "refresh_in_background", lambda log=print: None)
    newer = SimpleNamespace(
        records=[{"hex": "core1"}],
        fetched_at="2026-12-28T09:39:39+00:00",
        doc={
            "source": "OpenSky Network",
            "fetched_at": "2026-12-28T09:39:39+00:00",
            "feed_time": 2,
            "fields": world_feed.FIELDS,
            "aircraft": [],
        },
    )
    monkeypatch.setattr(world_feed, "aircraft_core", FakeCore("core", world=newer))
    records, fetched_at = world_feed.load(path)
    assert records == [{"hex": "core1"}] and fetched_at == newer.fetched_at

    older = SimpleNamespace(
        records=[{"hex": "old"}], fetched_at="2026-12-28T09:00:00+00:00", doc={}
    )
    monkeypatch.setattr(world_feed, "aircraft_core", FakeCore("core", world=older))
    records, _fetched_at = world_feed.load(path)
    assert records[0]["hex"] == "abc123"  # never regress the snapshot clock


def test_world_shadow_serves_file_and_compares(tmp_path, monkeypatch):
    path, _doc = _write_world(tmp_path)
    core = FakeCore("shadow")
    monkeypatch.setattr(world_feed, "aircraft_core", core)
    records, _fetched_at = world_feed.load(path)
    assert records[0]["hex"] == "abc123"
    assert len(core.shadow_world) == 1
