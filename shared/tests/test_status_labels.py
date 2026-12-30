"""Canonical Estimated/Live/Scheduled labels: exclusive, never false-live."""

from shared import status_labels as sl


def test_every_state_has_english_and_hebrew():
    for lang in ("en", "he"):
        assert set(sl.LABELS[lang]) == set(sl.STATES)
        assert all(sl.LABELS[lang].values())


def test_estimated_and_scheduled_never_become_live():
    for kind in ("estimated", "live_prediction", "predicted", "scheduled", "timetable"):
        assert sl.classify(kind, age_seconds=0, live_within_seconds=9999) != "live"


def test_live_needs_confirmed_age_and_threshold():
    assert sl.classify("live") == "unknown"
    assert sl.classify("live", age_seconds=10) == "unknown"
    assert sl.classify("live", live_within_seconds=60) == "unknown"
    assert sl.classify("live", age_seconds=61, live_within_seconds=60) == "unknown"
    assert sl.classify("live", age_seconds=-1, live_within_seconds=60) == "unknown"
    assert sl.classify("live", age_seconds=10, live_within_seconds=60) == "live"


def test_unknown_input_is_unknown_in_both_languages():
    for kind in (None, "", "nan", "whatever"):
        assert sl.label(kind) == "Status unknown"
        assert sl.label(kind, "he") == sl.LABELS["he"]["unknown"]


def test_labels_english_default_hebrew_toggle():
    assert sl.label("scheduled") == "Scheduled"
    assert sl.label("estimated", "he") == sl.LABELS["he"]["estimated"]
    assert sl.label("live", age_seconds=1, live_within_seconds=60) == "Live"
