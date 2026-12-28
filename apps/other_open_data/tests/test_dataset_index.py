"""other_open_data: crawlable static dataset index is generated from catalogue.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_index  # noqa: E402


def test_index_matches_catalogue_and_is_honest():
    items = json.loads((ROOT / "catalogue.json").read_text(encoding="utf-8"))
    html = build_index.build()
    assert html.startswith("<!doctype html>")
    assert html.count("<li>") == len(items)
    for needle in ("**Source:**".replace("**", ""), "Data as of:", "Coverage:", "Caveat:"):
        assert needle in html
    assert "no publisher field" in html
    assert "no licence field" in html
    assert "no last-modified field" in html
    assert "no Hebrew name field" in html
    assert "parked" in html
    assert "<script" not in html.lower()


def test_committed_index_is_current():
    committed = (ROOT / "static" / "dataset-index.html").read_text(encoding="utf-8")
    assert committed == build_index.build(), "re-run build_index.py after editing catalogue.json"
