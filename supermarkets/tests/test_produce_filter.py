import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import produce  # noqa: E402


def test_keep_fresh_keeps_fresh_records_and_logs_the_most_common_left_out(caplog):
    records = [
        {"key": "cucumber", "name": "מלפפון"},
        {"key": "cucumber", "name": "מלפפון במלח 7-9 560 גרם"},
        {"key": "cucumber", "name": "מלפפון במלח 7-9 560 גרם"},
        {"key": "eggplant", "name": "חציל במיונז 400 גרם"},
    ]
    with caplog.at_level(logging.INFO, logger="produce"):
        kept = produce._keep_fresh(records, "test")
    assert [r["name"] for r in kept] == ["מלפפון"]
    assert "kept 1, left out 3" in caplog.text
    assert "מלפפון במלח 7-9 560 גרם (×2)" in caplog.text


def test_keep_fresh_is_silent_when_nothing_is_left_out(caplog):
    records = [{"key": "cucumber", "name": "מלפפון"}]
    with caplog.at_level(logging.INFO, logger="produce"):
        kept = produce._keep_fresh(records, "test")
    assert kept == records
    assert "fresh filter" not in caplog.text
