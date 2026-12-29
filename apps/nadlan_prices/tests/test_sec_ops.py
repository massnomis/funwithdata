"""Security/ops basics: bounded uploads, plain errors, honest freshness."""

from __future__ import annotations

import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import freshness
import pytest
import workspace

HERE = Path(__file__).resolve().parents[1]


def test_streamlit_config_hides_tracebacks_and_bounds_uploads():
    config = tomllib.loads((HERE / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"
    assert config["server"]["maxUploadSize"] <= 2
    assert config["browser"]["gatherUsageStats"] is False


def test_workspace_import_rejects_oversized_file():
    with pytest.raises(ValueError, match="too large"):
        workspace.import_bytes(b"x" * (workspace.IMPORT_MAX_BYTES + 1))


def test_workspace_import_bounds_and_sanitises():
    views = [{"name": "v" * 500, "payload": {"town": "Alpha", "threshold": 999, "evil": {"x": 1}}}]
    ws = workspace.import_bytes(json.dumps({"views": views * (workspace.MAX_VIEWS + 5)}).encode())
    assert len(ws["views"]) == workspace.MAX_VIEWS
    notes = [{"town": "Alpha", "text": "n" * 2100, "author": "a" * 500}]
    cleaned = workspace._clean({"notes": notes * (workspace.MAX_NOTES + 5)})
    assert len(cleaned["notes"]) == workspace.MAX_NOTES
    ws["notes"] = cleaned["notes"]
    assert len(ws["views"][0]["name"]) == workspace.MAX_NAME_CHARS
    assert ws["views"][0]["payload"] == {"town": "Alpha", "threshold": 50.0}
    assert len(ws["notes"][0]["text"]) == workspace.MAX_NOTE_CHARS
    assert len(ws["notes"][0]["author"]) == workspace.MAX_AUTHOR_CHARS


def test_workspace_round_trip_still_works():
    ws = workspace.add_view(workspace.empty_workspace(), "TA watch", {"town": "Alpha", "threshold": 5})
    ws = workspace.add_note(ws, "Alpha", "Check premiums", author="Sam")
    again = workspace.import_bytes(workspace.export_bytes(ws))
    assert again["views"][0]["payload"] == {"town": "Alpha", "threshold": 5.0}
    assert again["notes"][0]["text"] == "Check premiums"


def test_freshness_publish_writes_once_until_it_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "__file__", str(tmp_path / "freshness.py"))
    at = datetime(2026, 12, 29, tzinfo=UTC)
    freshness.publish(at, "crawl", 3600)
    path = tmp_path / "static" / "freshness.json"
    first = path.stat().st_mtime_ns
    freshness.publish(at, "crawl", 3600)
    assert path.stat().st_mtime_ns == first
    freshness.publish(None, "no price data collected yet", 3600)
    assert json.loads(path.read_text())["at"] is None
