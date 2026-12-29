"""The ops README must name one authoritative health path.

Two health checkers are documented in ops/README.md: the PC systemd
ziondata-health.timer (every 3 minutes) and the older Mac launchd
checker (hourly). Triage must not have to guess which one is live, so
the README states the PC timer is authoritative and labels the launchd
section retired/rollback-only. These tests pin that wording.
"""

from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def test_readme_names_pc_timer_authoritative():
    text = _readme()
    assert "authoritative health check" in text
    assert "`ziondata-health.timer` above runs every 3 minutes" in text


def test_launchd_section_labelled_retired_rollback():
    text = _readme()
    assert "# Hourly health check (macOS launchd) — retired, rollback only" in text
    assert "kept only as a" in text
    assert "rollback/manual fallback" in text


def test_authoritative_statement_comes_before_launchd_section():
    text = _readme()
    authoritative = text.index("authoritative health check")
    launchd = text.index("# Hourly health check (macOS launchd)")
    assert authoritative < launchd
