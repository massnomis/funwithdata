"""Error card: unique Retry keys, honest timestamp wording, background retry."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_PRELUDE = f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"


def _run(body: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(_PRELUDE + body, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_two_error_cards_with_same_where_get_unique_retry_keys(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the deals scan")
ui.error_card("the deals scan")
"""
    )
    assert len(at.button) == 2
    assert len({b.key for b in at.button}) == 2


def test_error_card_does_not_claim_a_successful_load(monkeypatch):
    from datetime import datetime

    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: datetime(2026, 12, 23, 19, 10))
    at = _run(
        """
import ui
ui.error_card("fruit and vegetable prices")
"""
    )
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Price data last updated" in text
    assert "loaded successfully" not in text
    assert "עודכנו לאחרונה" in text
    assert "נטענו בהצלחה" not in text
    assert "את מחירי הפירות והירקות" in text


def test_retry_callback_runs_on_click(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import streamlit as st
import ui
ui.error_card("the deals scan", retry=lambda: st.session_state.__setitem__("retried", True))
"""
    )
    assert not at.session_state.get("retried")
    at.button[0].click().run()
    assert at.session_state["retried"] is True


def test_error_card_omits_freshness_when_price_provenance_is_unknown(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the store directory")
"""
    )
    text = " ".join(str(m.value) for m in at.markdown)
    assert "We couldn't load the store directory right now." in text
    assert "Price data" not in text
    assert "נתוני המחירים" not in text


def test_retry_click_shows_immediate_ack_and_disables_the_button(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import streamlit as st
import ui
def retry():
    st.session_state["retried"] = st.session_state.get("retried", 0) + 1
ui.error_card("the deals scan", retry=retry)
"""
    )
    before = " ".join(str(m.value) for m in at.markdown)
    assert "Retrying in the background" not in before
    assert at.button[0].disabled is False

    at.button[0].click().run()

    after = " ".join(str(m.value) for m in at.markdown)
    assert "Retrying in the background" in after
    assert "מנסים שוב ברקע" in after
    assert at.session_state["retried"] == 1
    assert at.button[0].disabled is True


def test_price_timestamp_comes_from_price_data_not_osm_or_directory_caches(tmp_path, monkeypatch):
    import pandas as pd
    import ui

    monkeypatch.setattr(ui, "CACHE_DIR", str(tmp_path))
    # Newer unrelated caches: never evidence about prices.
    (tmp_path / "chains.json").write_text("{}")
    (tmp_path / "pipeline.json").write_text("{}")
    pd.DataFrame(
        {"updated": pd.to_datetime(["2026-12-23T08:00:00Z", "2026-12-23T09:59:00Z"], utc=True)}
    ).to_parquet(tmp_path / "produce_prices.parquet")

    got = ui._price_data_at("fruit and vegetable prices")
    assert got is not None
    assert got.isoformat() == "2026-12-23T11:59:00+02:00"
    # Pages whose prices come from somewhere else get no guessed timestamp.
    assert ui._price_data_at("the store directory") is None
    assert ui._price_data_at("this page") is None


def test_deals_price_timestamp_uses_both_price_sources(tmp_path, monkeypatch):
    import pandas as pd
    import ui

    monkeypatch.setattr(ui, "CACHE_DIR", str(tmp_path))
    pd.DataFrame({"updated": pd.to_datetime(["2026-12-23T07:00:00Z"], utc=True)}).to_parquet(
        tmp_path / "produce_prices.parquet"
    )
    pd.DataFrame({"last_changed": pd.to_datetime(["2026-12-23T03:56:00Z"], utc=True)}).to_parquet(
        tmp_path / "catalog_store_deals.parquet"
    )

    got = ui._price_data_at("the deals scan")
    assert got is not None
    assert got.isoformat() == "2026-12-23T09:00:00+02:00"
    assert ui._price_data_at("the product catalogue") == got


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


class _BlockingJob:
    def __init__(self):
        self.STATUS = types.SimpleNamespace(state="error")
        self.calls: list[bool] = []
        self.release = threading.Event()
        self.done = threading.Event()
        self.started = threading.Event()

    def is_building(self) -> bool:
        return False

    def refresh(self, force: bool = False) -> None:
        self.calls.append(force)
        self.started.set()
        self.release.wait(5)
        self.done.set()


def test_retry_failed_ignores_repeated_clicks_while_a_worker_is_queued(monkeypatch):
    import jobs

    produce = _BlockingJob()
    catalog = _FakeJob("idle")
    monkeypatch.setattr(jobs, "produce", produce)
    monkeypatch.setattr(jobs, "catalog", catalog)
    monkeypatch.setattr(jobs, "file_lock", lambda name: contextlib.nullcontext(True))
    monkeypatch.setattr(jobs, "_retry_pending", set())

    assert jobs.retry_failed() == ["produce"]
    assert produce.started.wait(2)
    # A second click before the first worker finishes must not start another worker.
    assert jobs.retry_failed() == []
    produce.release.set()
    assert produce.done.wait(2)
    deadline = time.time() + 2
    while jobs._retry_pending and time.time() < deadline:
        time.sleep(0.01)
    assert jobs._retry_pending == set()
    assert produce.calls == [True]
