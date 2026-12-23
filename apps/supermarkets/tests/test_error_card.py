"""Error card: stable Retry keys, honest timestamp wording, background retry."""

from __future__ import annotations

import contextlib
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_PRELUDE = f"import sys; sys.path.insert(0, {str(ROOT)!r})\nimport ui; ui.begin_run()\n"


def _run(body: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(_PRELUDE + body, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_two_error_cards_with_same_where_get_unique_and_stable_retry_keys(monkeypatch):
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
    keys = [b.key for b in at.button]
    at.run()
    assert [b.key for b in at.button] == keys


def test_retry_key_is_the_same_across_a_plain_rerun(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the deals scan")
"""
    )
    assert [b.key for b in at.button] == ["retry-the deals scan"]
    at.run()
    at.run()
    assert [b.key for b in at.button] == ["retry-the deals scan"]


def test_app_starts_each_rerun_with_a_fresh_error_card_key_sequence():
    assert "ui.begin_run()" in (ROOT / "app.py").read_text(encoding="utf-8")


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


def test_error_card_uses_plain_visitor_name_not_an_internal_job_name(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the deals scan")
"""
    )
    text = " ".join(str(m.value) for m in at.markdown)
    assert "We couldn't load deals right now." in text
    assert "deals scan" not in text


def test_retry_click_shows_job_tied_ack_and_one_action_at_a_time(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import streamlit as st
import ui
def retry():
    st.session_state["retried"] = st.session_state.get("retried", 0) + 1
    st.session_state["active"] = True
    return ["catalog"]
ui.error_card(
    "the deals scan",
    retry=retry,
    retry_active=lambda names: st.session_state.get("active", False),
)
"""
    )
    before = " ".join(str(m.value) for m in at.markdown)
    assert "Retry started in the background" not in before
    assert at.button[0].disabled is False
    key = at.button[0].key

    at.button[0].click().run()

    after = " ".join(str(m.value) for m in at.markdown)
    # The action keeps its identity (and so focus) when Retry becomes Check again.
    assert at.button[0].key == key
    assert "Retry started in the background" in after
    assert "הניסיון החוזר הופעל ברקע" in after
    assert at.session_state["retried"] == 1
    # One clear action replaces Retry while the job runs: no disabled Retry + Check again pair.
    assert len(at.button) == 1
    assert at.button[0].label.startswith("Check again")
    assert not at.button[0].disabled

    # The job finishes but still fails: the acknowledgement stops saying it is running
    # and Retry becomes available again.
    at.session_state["active"] = False
    at.run()
    finished = " ".join(str(m.value) for m in at.markdown)
    assert "The last retry finished" in finished
    assert "הניסיון החוזר האחרון הסתיים" in finished
    assert len(at.button) == 1
    assert at.button[0].label.startswith("Retry")
    assert at.button[0].key == key
    assert not at.button[0].disabled


def test_error_card_is_compact_and_has_no_nested_note_box(monkeypatch):
    from datetime import datetime

    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: datetime(2026, 12, 23, 19, 10))
    at = _run(
        """
import ui
ui.error_card("the deals scan")
"""
    )
    html = " ".join(str(m.value) for m in at.markdown)
    assert "class='error-copy'" in html
    assert "class='note" not in html
    assert "grid-template-columns: repeat(auto-fit, minmax(250px, 1fr))" in ui._CSS
    assert "overflow-wrap: anywhere" in ui._CSS
    assert "<div lang='en' dir='ltr'>" in html
    assert "<div lang='he' dir='rtl' style='text-align:right'>" in html
    assert "Price data last updated: 23 Dec 2026, 19:10 (Israel time)." in html
    assert "נתוני המחירים עודכנו לאחרונה" in html
    assert len(at.button) == 1


def test_retry_check_action_recovers_when_the_job_loaded_the_data(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import streamlit as st
import ui
if st.session_state.get("loaded"):
    st.write("Price data is ready")
else:
    def retry():
        st.session_state["active"] = True
        return ["catalog"]
    ui.error_card(
        "the deals scan",
        retry=retry,
        retry_active=lambda names: st.session_state.get("active", False),
    )
"""
    )
    at.button[0].click().run()
    assert len(at.button) == 1
    assert at.button[0].label.startswith("Check again")

    at.session_state["active"] = False
    at.session_state["loaded"] = True
    at.button[0].click().run()
    assert not at.exception
    assert "Price data is ready" in " ".join(str(m.value) for m in at.markdown)
    assert not at.button


def test_retry_ack_slot_keeps_its_place_and_the_button_key(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the deals scan", retry=lambda: ["catalog"], retry_active=lambda names: True)
"""
    )
    before = [str(m.value) for m in at.markdown]
    assert len(before) == 2
    assert "retry-slot" in before[1] and "retry-ack" not in before[1]
    key = at.button[0].key

    at.button[0].click().run()

    after = [str(m.value) for m in at.markdown]
    assert len(after) == len(before)
    assert "retry-slot" in after[1] and "Retry started in the background" in after[1]
    assert at.button[0].key == key
    assert at.button[0].label.startswith("Check again")


def test_two_cards_at_the_same_where_keep_their_own_acknowledgement(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import ui
ui.error_card("the deals scan", retry=lambda: ["catalog"], retry_active=lambda names: True)
ui.error_card("the deals scan", retry=lambda: ["catalog"], retry_active=lambda names: True)
"""
    )
    assert [b.key for b in at.button] == ["retry-the deals scan", "retry-the deals scan-2"]
    at.button[0].click().run()
    text = " ".join(str(m.value) for m in at.markdown)
    assert text.count("Retry started in the background") == 1
    assert at.button[0].label.startswith("Check again")
    assert at.button[1].label.startswith("Retry")


def test_stale_retry_ack_is_cleared_when_a_card_returns(monkeypatch):
    import ui

    monkeypatch.setattr(ui, "_price_data_at", lambda where: None)
    at = _run(
        """
import streamlit as st
import ui
if st.session_state.get("show", True):
    ui.error_card("the deals scan", retry=lambda: ["catalog"], retry_active=lambda names: True)
else:
    st.write("No error card on this page")
"""
    )
    at.button[0].click().run()
    assert "Retry started in the background" in " ".join(str(m.value) for m in at.markdown)

    at.session_state["show"] = False
    at.run()
    at.session_state["show"] = True
    at.run()

    text = " ".join(str(m.value) for m in at.markdown)
    assert "Retry started in the background" not in text
    assert "The last retry finished" not in text
    assert at.button[0].label.startswith("Retry")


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


def test_error_timestamp_matches_failed_source_not_newest_other_source(tmp_path, monkeypatch):
    import pandas as pd
    import ui

    monkeypatch.setattr(ui, "CACHE_DIR", str(tmp_path))
    pd.DataFrame({"updated": pd.to_datetime(["2026-12-23T07:00:00Z"], utc=True)}).to_parquet(
        tmp_path / "produce_prices.parquet"
    )
    pd.DataFrame({"last_changed": pd.to_datetime(["2026-12-23T03:56:00Z"], utc=True)}).to_parquet(
        tmp_path / "catalog_store_deals.parquet"
    )

    produce = ui._price_data_at("fruit and vegetable prices")
    assert produce is not None and produce.isoformat() == "2026-12-23T09:00:00+02:00"
    # A failed catalog/deals scan uses the catalog timestamp, never the newer produce one.
    for where in ("the deals scan", "the product catalogue"):
        got = ui._price_data_at(where)
        assert got is not None and got.isoformat() == "2026-12-23T05:56:00+02:00"

    # If that source's own file is missing, omit the timestamp instead of falling back.
    (tmp_path / "catalog_store_deals.parquet").unlink()
    assert ui._price_data_at("the deals scan") is None
    assert ui._price_data_at("the product catalogue") is None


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
    deadline = time.time() + 2
    while jobs._retry_pending and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.retry_active(["produce"]) is False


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
    assert jobs.retry_active(["produce"]) is True
    produce.release.set()
    assert produce.done.wait(2)
    deadline = time.time() + 2
    while jobs._retry_pending and time.time() < deadline:
        time.sleep(0.01)
    assert jobs._retry_pending == set()
    assert jobs.retry_active(["produce"]) is False
    assert produce.calls == [True]


def test_retry_can_start_again_after_a_worker_finishes_but_the_job_still_fails(monkeypatch):
    import jobs

    produce = _FakeJob("error")
    catalog = _FakeJob("idle")
    monkeypatch.setattr(jobs, "produce", produce)
    monkeypatch.setattr(jobs, "catalog", catalog)
    monkeypatch.setattr(jobs, "file_lock", lambda name: contextlib.nullcontext(True))
    monkeypatch.setattr(jobs, "_retry_pending", set())

    assert jobs.retry_failed() == ["produce"]
    assert produce.done.wait(2)
    deadline = time.time() + 2
    while jobs._retry_pending and time.time() < deadline:
        time.sleep(0.01)
    assert jobs.retry_active(["produce"]) is False

    produce.done.clear()
    assert jobs.retry_failed() == ["produce"]
    assert produce.done.wait(2)
    assert produce.called == [True, True]
