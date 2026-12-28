"""Mapping Aliyah serves its file in every towns mode; core only shadows."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def test_load_serves_the_file_in_core_mode(monkeypatch):
    monkeypatch.setenv("ZIONDATA_TOWNS_SOURCE", "core")
    monkeypatch.setenv("ZIONDATA_CORE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("ZION_API_TOKEN", raising=False)
    monkeypatch.setattr(mapdata.towns, "_default", mapdata.towns.TownsAdapter())
    collection = mapdata.load()
    assert len(collection["features"]) > 1000  # the localities, untouched
