"""Pipeline status must not say healthy when no chain feed is fresh.

Live on 2026-12-28 the upstream reported status "healthy" with 0 of 79
feeds fresh and the newest file 37 hours old; the overview repeated it.
"""

from __future__ import annotations

import pandas as pd

from app.frames import pipeline_status


def _feeds(hours):
    return pd.DataFrame({"hours": hours})


def test_no_fresh_feeds_is_behind_not_healthy():
    assert pipeline_status({"status": "healthy"}, _feeds([36.8] * 67 + [100.0] * 12)) == "behind"


def test_some_fresh_feeds_is_degraded():
    assert pipeline_status({"status": "healthy"}, _feeds([2.0, 40.0, 50.0])) == "degraded"


def test_mostly_fresh_keeps_upstream_word():
    assert pipeline_status({"status": "healthy"}, _feeds([2.0, 3.0, 40.0])) == "healthy"


def test_no_feeds_falls_back_to_upstream():
    assert pipeline_status({"status": "healthy"}, _feeds([])) == "healthy"
    assert pipeline_status({}, _feeds([])) == "unknown"
