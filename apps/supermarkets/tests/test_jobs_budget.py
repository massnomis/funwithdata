"""No background job may starve the ones behind it: budgets, order, breaker, backoff.

The failure this guards: the catalog job grinding term after term against a
504ing upstream (each term retried), holding the jobs loop so the meat &
cheese collection behind it never ran, and a restart resetting the failure
backoff so the grind started again at once.
"""

import json
import time
from types import SimpleNamespace

import pandas as pd
import pytest

import alerts
import catalog
import jobs
import meat_cheese as MC
import produce
from osm_client import OSMError


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        jobs.data, "_chains_and_stores", lambda: (pd.DataFrame(), pd.DataFrame())
    )
    monkeypatch.setattr(jobs.data, "_pipeline_raw", lambda: {"chainStatuses": []})
    monkeypatch.setattr(jobs, "_pipeline_warmed_at", 0.0)
    return tmp_path


def _fake_jobs(monkeypatch, failing=()):
    """Replace every job module with a recorder. Returns [(name, deadline)]."""
    calls = []
    for name in ("wholesale", "meat_cheese", "store_locations", "produce", "catalog"):
        module = SimpleNamespace(STATUS=SimpleNamespace(state="idle"))

        def refresh(deadline=None, _name=name, _module=module):
            calls.append((_name, deadline))
            _module.STATUS.state = "error" if _name in failing else "idle"

        module.refresh = refresh
        monkeypatch.setattr(jobs, name, module)
    return calls


def _simulate_restart():
    jobs._failures.clear()
    jobs._retry_at.clear()
    jobs._backoff_loaded_path = None


def test_run_once_order_puts_meat_before_catalog_with_budgets(cache, monkeypatch):
    calls = _fake_jobs(monkeypatch)
    before = time.monotonic()
    jobs.run_once()
    after = time.monotonic()
    assert [name for name, _ in calls] == [
        "wholesale",
        "meat_cheese",
        "store_locations",
        "produce",
        "catalog",
    ]
    for name, deadline in calls:
        assert before + jobs.JOB_BUDGET_SEC[name] <= deadline <= after + jobs.JOB_BUDGET_SEC[name]


def test_failed_job_backoff_survives_a_restart(cache, monkeypatch):
    calls = _fake_jobs(monkeypatch, failing={"catalog"})
    jobs.run_once()
    assert (cache / jobs.BACKOFF_FILE_NAME).exists()
    _simulate_restart()
    calls.clear()
    jobs.run_once()
    names = [name for name, _ in calls]
    assert "catalog" not in names  # still in backoff, not re-ground after restart
    assert "meat_cheese" in names


def test_dying_mid_job_does_not_reset_the_backoff(cache, monkeypatch):
    # A provisional entry is written when the job starts; if the process dies
    # before the outcome, the next start waits budget + backoff.
    jobs._note_started("catalog", jobs.JOB_BUDGET_SEC["catalog"])
    _simulate_restart()
    calls = _fake_jobs(monkeypatch)
    jobs.run_once()
    assert "catalog" not in [name for name, _ in calls]


def test_success_clears_the_persisted_backoff(cache, monkeypatch):
    jobs._note_started("catalog", 60)
    jobs._note_outcome("catalog", True)
    assert json.loads((cache / jobs.BACKOFF_FILE_NAME).read_text())["catalog"]["failures"] == 1
    jobs._note_started("catalog", 60)
    jobs._note_outcome("catalog", False)
    assert "catalog" not in json.loads((cache / jobs.BACKOFF_FILE_NAME).read_text())


def test_a_corrupt_backoff_file_is_ignored(cache, monkeypatch):
    (cache / jobs.BACKOFF_FILE_NAME).write_text("{not json")
    _simulate_restart()
    calls = _fake_jobs(monkeypatch)
    jobs.run_once()
    assert len(calls) == 5


def test_catalog_search_stops_early_when_the_upstream_is_down(monkeypatch):
    monkeypatch.setattr(catalog.time, "sleep", lambda _s: None)
    monkeypatch.setattr(catalog, "TERMS", {"dairy": tuple(f"term{i}" for i in range(85))})
    searched = []

    class Down:
        def search(self, term, limit=100, offset=0):
            searched.append(term)
            raise OSMError("HTTP 504", status=504)

    with pytest.raises(produce.IncompleteRun, match="stopping early"):
        catalog._candidates(Down())
    # Each tried term is retried 3x; the breaker must trip long before all 85.
    assert len(set(searched)) < 40


def test_catalog_search_past_its_deadline_starts_nothing():
    class Down:
        def search(self, *args, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("searched past the deadline")

    with pytest.raises(produce.IncompleteRun, match="time budget"):
        catalog._candidates(Down(), deadline=time.monotonic() - 1)


def test_catalog_pricing_stops_early_when_the_upstream_is_down(monkeypatch):
    monkeypatch.setattr(catalog.time, "sleep", lambda _s: None)
    cands = pd.DataFrame(
        {
            "barcode": [10_000_000 + i for i in range(200)],
            "name": ["x"] * 200,
            "category": ["dairy"] * 200,
            "term": ["חלב"] * 200,
            "feeds": [10] * 200,
        }
    )
    monkeypatch.setattr(catalog, "_candidates", lambda client, deadline=None: cands)
    priced = []

    class Down:
        def __init__(self, max_parallel=4):
            pass

        def cross_chain(self, barcode):
            priced.append(barcode)
            raise OSMError("HTTP 504", status=504)

    monkeypatch.setattr(catalog, "OSMClient", Down)
    with pytest.raises(produce.IncompleteRun, match="stopping early"):
        catalog.build()
    assert len(set(priced)) < 60


def test_produce_discovery_stops_early_when_the_upstream_is_down(monkeypatch, tmp_path):
    monkeypatch.setattr(produce, "RECORDS_FILE", str(tmp_path / "records.json"))
    monkeypatch.setattr(produce, "_job_client", lambda: None)
    monkeypatch.setattr(produce, "_pick_stores", lambda: [{"brand": "b", "store_id": "s"}])
    monkeypatch.setattr(produce, "PRODUCE_QUERIES", tuple(f"q{i}" for i in range(85)))
    searched = []

    def down(_client, _store_id, query, deadline=None):
        searched.append(query)
        raise OSMError("down")

    monkeypatch.setattr(produce, "_search_store", down)
    with pytest.raises(produce.IncompleteRun, match="stopping early"):
        produce.discover()
    assert len(searched) < 40
    assert not (tmp_path / "records.json").exists()


def test_meat_collection_does_not_retry_every_term_when_nothing_answered(monkeypatch):
    searched = []

    def down(term):
        searched.append(term)
        raise RuntimeError("504 from upstream")

    monkeypatch.setattr(MC.D, "refresh_search", down)
    record = MC.collect()
    total_terms = sum(len(spec["search"]) for spec in MC.AISLES.values())
    assert len(searched) == total_terms  # one try each, no immediate retry round
    assert record["complete"] is False
    assert len(record["failed_terms"]) == total_terms


def test_meat_collection_past_its_deadline_starts_nothing(monkeypatch):
    def down(term):  # pragma: no cover - must not be called
        raise AssertionError("searched past the deadline")

    monkeypatch.setattr(MC.D, "refresh_search", down)
    record = MC.collect(deadline=time.monotonic() - 1)
    assert record["complete"] is False
    assert all(a["terms"] == 0 for a in record["aisles"].values())


def test_aisles_past_their_deadline_start_nothing(monkeypatch):
    def build(aisle):  # pragma: no cover - must not be called
        raise AssertionError("built an aisle past the deadline")

    monkeypatch.setattr(alerts, "build_aisle", build)
    assert alerts.refresh_aisles(deadline=time.monotonic() - 1) == {}


def test_gate_skipped_units_cannot_be_diluted_into_a_write():
    # Breaker trips at 9/16 failed; the rest are refused. In-flight
    # successes then dilute the share under half, but the stage still
    # covered almost none of its input, so check must still refuse.
    gate = produce.RunGate("catalog pricing", deadline=None)
    for i in range(16):
        assert gate.admit(2000)
        gate.note(i < 9)
    assert not gate.admit(2000)  # breaker: rest not started
    for _ in range(4):
        gate.note(False)  # in-flight successes land late
    with pytest.raises(produce.IncompleteRun, match="stopping early"):
        gate.check(2000)


def test_only_one_process_owns_the_jobs_loop(cache, monkeypatch):
    # The dedicated jobs unit and the app both call start(); exactly one
    # may run the loop, and the loser must stay unstarted so its next
    # call (the app's next session) can take over if the owner dies.
    import fcntl

    monkeypatch.setattr(jobs, "_started", False)
    monkeypatch.setattr(jobs, "_owner_file", None)
    started_threads = []
    monkeypatch.setattr(
        jobs.threading, "Thread",
        lambda **kw: started_threads.append(kw) or _NoopThread(),
    )
    # Another process holds the owner flock.
    holder = open(cache / ".jobs-owner.lock", "a")
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert jobs.start() is False
        assert jobs._started is False
        assert started_threads == []
    finally:
        holder.close()  # owner died: the kernel drops the flock
    assert jobs.start() is True
    assert len(started_threads) == 3  # aisles, collection queue, jobs loop
    assert jobs.start() is True  # already started: no second set
    assert len(started_threads) == 3


class _NoopThread:
    def start(self):
        pass


def test_pipeline_copy_is_warmed_by_the_jobs_loop_not_a_visitor(cache, monkeypatch):
    # The saved pipeline copy aged 37h when only the Streamlit warmer
    # refreshed it and no visitor session started it after a restart.
    warmed = []
    monkeypatch.setattr(
        jobs.data, "_pipeline_raw", lambda: warmed.append(True) or {"chainStatuses": [{}]}
    )
    _fake_jobs(monkeypatch)
    jobs.run_once()
    assert warmed == [True]
    jobs.run_once()  # not due again for half an hour
    assert warmed == [True]
    assert jobs.warm_pipeline_if_due(now=time.time() + jobs.PIPELINE_WARM_EVERY_SEC + 1)
    assert warmed == [True, True]


def test_pipeline_warm_failure_does_not_break_the_loop(cache, monkeypatch):
    def down():
        raise RuntimeError("upstream down")

    monkeypatch.setattr(jobs.data, "_pipeline_raw", down)
    _fake_jobs(monkeypatch)
    jobs.run_once()  # must not raise; the saved copy keeps serving
