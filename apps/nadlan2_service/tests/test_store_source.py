"""B6 service seam: place-search source dispatch in api.store.Store."""

import importlib.util
import sqlite3
import sys
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1]

# Load the service package under a unique name: plain `api` collides
# with apps/flight_radar/api.py when both suites run in one pytest.
_spec = importlib.util.spec_from_file_location(
    "nadlan2_api",
    SERVICE / "api" / "__init__.py",
    submodule_search_locations=[str(SERVICE / "api")],
)
_pkg = importlib.util.module_from_spec(_spec)
sys.modules["nadlan2_api"] = _pkg
_spec.loader.exec_module(_pkg)
store_mod = importlib.import_module("nadlan2_api.store")
load_settings = importlib.import_module("nadlan2_api.config").load_settings
Store = store_mod.Store


class FakeCore:
    def __init__(self, mode, results=None, exc=None):
        self._mode = mode
        self.results = results or [
            {
                "kind": "settlement",
                "id": 5000,
                "name": "core town",
                "town_code": 5000,
                "town": "core town",
                "lat": 32.0,
                "lon": 34.8,
            }
        ]
        self.exc = exc
        self.shadow_calls = []

    def source_mode(self):
        return self._mode

    def search_places(self, text, limit=20):
        if self.exc is not None:
            raise self.exc
        return self.results

    def shadow_compare_search(self, text, results):
        self.shadow_calls.append(results)


def _store(tmp_path):
    db = tmp_path / "nadlan.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE places (kind TEXT, id INTEGER, name TEXT, "
            "settlement_id INTEGER, settlement_name TEXT, lat REAL, lon REAL)"
        )
        conn.execute(
            "INSERT INTO places VALUES ('settlement', 472, 'אבו גוש', 472, 'אבו גוש', 31.8, 35.1)"
        )
    settings = load_settings({"NADLAN_DB": str(db)})
    return Store(settings)


def test_file_mode_serves_sqlite_and_never_calls_core(tmp_path, monkeypatch):
    monkeypatch.setattr(
        store_mod,
        "property_core",
        FakeCore("file", exc=AssertionError("core must not be called")),
    )
    results = _store(tmp_path).search_places("אבו")
    assert [r["name"] for r in results] == ["אבו גוש"]


def test_core_mode_serves_core(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "property_core", FakeCore("core"))
    results = _store(tmp_path).search_places("anything")
    assert [r["name"] for r in results] == ["core town"]


def test_core_rejection_falls_back_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "property_core", FakeCore("core", exc=ValueError("partial")))
    results = _store(tmp_path).search_places("אבו")
    assert [r["name"] for r in results] == ["אבו גוש"]


def test_shadow_serves_sqlite_and_compares(tmp_path, monkeypatch):
    core = FakeCore("shadow")
    monkeypatch.setattr(store_mod, "property_core", core)
    results = _store(tmp_path).search_places("אבו")
    assert [r["name"] for r in results] == ["אבו גוש"]
    assert len(core.shadow_calls) == 1
