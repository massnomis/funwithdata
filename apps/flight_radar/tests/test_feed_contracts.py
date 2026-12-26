"""Drifted or gutted feed answers must fail loudly, not read as empty/fresh."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import schedule  # noqa: E402
from sky import adsb, world_feed  # noqa: E402


def test_adsb_missing_aircraft_list_is_a_failure_not_an_empty_sky():
    assert adsb._aircraft({"aircraft": []}) is None
    assert adsb._aircraft({"ac": "nope"}) is None
    assert adsb._aircraft({"ac": []}) == []  # a real empty answer stays empty


def test_opensky_compact_drops_impossible_or_swapped_positions():
    good = ["abc123", "ELY1", "Israel", 0, 0, 34.9, 32.0, 1000, False, 100, 90]
    swapped = ["def456", "ELY2", "Israel", 0, 0, 32.0, 134.9, 1000, False, 100, 90]
    text = ["ghi789", "ELY3", "Israel", 0, 0, "34.9", "32.0", 1000, False, 100, 90]
    rows = world_feed.compact({"states": [good, swapped, text]})
    assert [r[0] for r in rows] == ["abc123"]


def test_opensky_empty_answer_never_overwrites_the_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "world.json"
    world_feed.write([["x"]], int(time.time()), path)
    before = path.read_text()

    class Resp:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"time": %d, "states": []}' % int(time.time())

    monkeypatch.setattr(world_feed, "PATH", path)
    monkeypatch.setattr(world_feed.urllib.request, "urlopen", lambda *a, **k: Resp())
    assert "keeping the last snapshot" in world_feed.fetch_and_write()
    assert path.read_text() == before


def test_flight_table_all_blank_times_is_a_failure():
    with pytest.raises(ValueError):
        schedule.parse([{"CHOPER": "LY", "CHFLTN": "1", "CHAORD": "D", "CHSTOL": None,
                         "CHPTOL": None, "CHLOC1": "LHR", "CHLOC1D": "", "CHLOC1T": "",
                         "CHLOCCT": "", "CHTERM": "", "CHRMINE": "", "CHOPERD": ""}])
