"""Error card: unique Retry keys, honest timestamp wording, background retry."""

from __future__ import annotations

import contextlib
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PRELUDE = f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"


def _run(body: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(_PRELUDE + body, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_two_error_cards_with_same_where_get_unique_retry_keys():
    at = _run(
        """
import ui
ui._last_loaded = lambda: None
ui.error_card("the deals scan")
ui.error_card("the deals scan")
"""
    )
    assert len(at.button) == 2
    assert len({b.key for b in at.button}) == 2


def test_error_card_does_not_claim_a_successful_load():
    at = _run(
        """
from datetime import datetime
import ui
ui._last_loaded = lambda: datetime(2026, 12, 23, 19, 10)
ui.error_card("fruit and vegetable prices")
"""
    )
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Price data last updated" in text
    assert "loaded successfully" not in text
    assert "עודכנו לאחרונה" in text
    assert "נטענו בהצלחה" not in text
    assert "את מחירי הפירות והירקות" in text


def test_retry_callback_runs_on_click():
    at = _run(
        """
import streamlit as st
import ui
ui._last_loaded = lambda: None
ui.error_card("the deals scan", retry=lambda: st.session_state.__setitem__("retried", True))
"""
    )
    assert not at.session_state.get("retried")
    at.button[0].click().run()
    assert at.session_state["retried"] is True


class _FakeJob:
    def __init__(self, state: str, building: bool = False):
        self.STATUS = types.SimpleNamespace(state=state)
        self.building = building
        self.called: list[bool] = []
        self.done = threading.Event()

    def is_building(self) -> bool:
        return self.building

    def refresh(self, force: bool = False) -> None:
        self.called.append(force)
        self.done.set()


def test_retry_failed_starts_only_failed_idle_jobs(monkeypatch):
    import jobs

    produce = _FakeJob("error")
    catalog = _FakeJob("error", building=True)
    monkeypatch.setattr(jobs, "produce", produce)
    monkeypatch.setattr(jobs, "catalog", catalog)
    monkeypatch.setattr(jobs, "file_lock", lambda name: contextlib.nullcontext(True))

    assert jobs.retry_failed() == ["produce"]
    assert produce.done.wait(2)
    assert produce.called == [True]
    assert catalog.called == []
