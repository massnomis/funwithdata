"""Hub copy-honesty: Estimated/Scheduled exist, unknown never reads Live."""

from pathlib import Path

INDEX = (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")


def test_estimated_and_scheduled_labels_in_both_languages():
    assert "estimated:'Estimated'" in INDEX
    assert "scheduled:'Scheduled'" in INDEX
    assert "estimated:'משוער'" in INDEX
    assert "scheduled:'מתוכנן'" in INDEX


def test_no_status_fallback_is_unknown_not_live():
    assert "Status unknown" in INDEX
    assert "unknown:'Live'" not in INDEX
    assert "estimated:'Live'" not in INDEX
    assert "scheduled:'Live'" not in INDEX
