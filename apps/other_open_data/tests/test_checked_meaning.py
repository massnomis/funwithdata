"""other_open_data: Checked means fetch time, not source publication date."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _app() -> str:
    return (ROOT / "app.py").read_text(encoding="utf-8")


def test_checked_is_fetch_time_not_publication_date():
    app = _app()
    # Per-tab source line says so where the Checked time is printed.
    assert "our fetch time, {provenance.cache_note()}" in app  # renders "cached ≤15 min"
    assert "not the source\u2019s publication date" in app
    # Trust strip and About/Vintage agree; the old conflation is gone.
    assert "never a fixed date" not in app
    assert "is the real timestamp" not in app
    assert "a source can publish rarely and still be fetched today" in app


def test_overview_says_how_this_differs_from_dedicated_sites():
    app = _app()
    assert "Unlike the dedicated ziondata.link sites" in app
    assert "do not have their own site yet" in app
