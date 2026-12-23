"""Store placement: the street-only retry, hand-placed pins, and the list of stores still unplaced."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "tools", "geocode_stores.py")


@pytest.fixture()
def gs(tmp_path, monkeypatch):
    """The geocode tool, with its cache folder pointed at a temp dir."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    spec = importlib.util.spec_from_file_location("geocode_stores", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(mod, "PINS_FILE", str(tmp_path / "store_pins.csv"))
    monkeypatch.setattr(mod, "UNPLACED_FILE", str(tmp_path / "unplaced_stores.csv"))
    return mod


class FakeAsker:
    """Stands in for store_locations.Nominatim: a dict of known queries, a cache like the real one."""

    def __init__(self, known):
        self.known = known
        self.cache = {}
        self.calls = []

    def __call__(self, q):
        self.calls.append(q)
        hit = self.known.get(q)
        self.cache[q] = list(hit) if hit else None
        return tuple(hit) if hit else None


def test_street_for_drops_house_number_and_floor(gs):
    assert gs.street_for("שד ההסתדרות 55") == "שד ההסתדרות"
    assert gs.street_for("דרך חיפה 52") == "דרך חיפה"
    assert gs.street_for("55 שד ההסתדרות") == "שד ההסתדרות"
    assert gs.street_for("שדרות המדע 77 קומה 2") == "שדרות המדע"
    assert gs.street_for("רודנסקי שמואל 5") == "רודנסקי שמואל"
    assert gs.street_for("מגדל העמק") == "מגדל העמק"  # no number: unchanged
    assert gs.street_for("") == ""


def test_locate_retries_the_street_when_the_full_address_misses(gs):
    stores = pd.DataFrame(
        [{"store_id": "a", "is_live": True, "address": "שד ההסתדרות 55", "city": "חיפה"}]
    )
    street_q = gs.query_for("שד ההסתדרות", "חיפה")
    asker = FakeAsker({street_q: (32.8076, 35.0636, "חיפה")})
    found = gs.locate(stores, asker)
    assert found == {"a": [32.8076, 35.0636, street_q]}
    assert asker.calls[0] == gs.query_for("שד ההסתדרות 55", "חיפה")


def test_locate_keeps_the_full_address_hit_without_a_retry(gs):
    stores = pd.DataFrame(
        [{"store_id": "a", "is_live": True, "address": "דרך חיפה 52", "city": "קרית אתא"}]
    )
    full_q = gs.query_for("דרך חיפה 52", "קרית אתא")
    asker = FakeAsker({full_q: (32.80, 35.07, "קרית אתא")})
    found = gs.locate(stores, asker)
    assert found["a"][2] == full_q
    assert len(asker.calls) == 1


def test_locate_skips_stores_without_an_address_and_dead_stores(gs):
    stores = pd.DataFrame(
        [
            {"store_id": "no_addr", "is_live": True, "address": "", "city": "חיפה"},
            {"store_id": "closed", "is_live": False, "address": "דרך חיפה 52", "city": "חיפה"},
        ]
    )
    asker = FakeAsker({})
    assert gs.locate(stores, asker) == {}
    assert asker.calls == []


def test_pins_win_over_geocoding(gs, tmp_path):
    (tmp_path / "store_pins.csv").write_text(
        "store_id,lat,lon\na,32.5,35.5\nb,,\nc,notanumber,35.1\n", encoding="utf-8"
    )
    stores = pd.DataFrame(
        [{"store_id": "a", "is_live": True, "address": "דרך חיפה 52", "city": "חיפה"}]
    )
    asker = FakeAsker({gs.query_for("דרך חיפה 52", "חיפה"): (32.8, 35.0, "חיפה")})
    pins = gs.load_pins()
    assert pins == {"a": [32.5, 35.5]}  # blank and bad rows are skipped, not fatal
    found = gs.locate(stores, asker, pins=pins)
    assert found["a"][:2] == [32.5, 35.5]


def test_write_unplaced_lists_live_stores_without_a_point(gs, tmp_path):
    stores = pd.DataFrame(
        [
            {
                "store_id": "a",
                "is_live": True,
                "banner": "Rami Levy",
                "store_name": "X",
                "city": "חיפה",
                "address": "",
            },
            {
                "store_id": "b",
                "is_live": True,
                "banner": "Victory",
                "store_name": "Y",
                "city": "רחובות",
                "address": "הרצל 1",
            },
            {
                "store_id": "c",
                "is_live": False,
                "banner": "Osher Ad",
                "store_name": "Z",
                "city": "בני ברק",
                "address": "",
            },
        ]
    )
    n = gs.write_unplaced(stores, {"b"})
    assert n == 1
    with open(tmp_path / "unplaced_stores.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["store_id"] for r in rows] == ["a"]
    assert rows[0]["lat"] == "" and rows[0]["lon"] == ""
