"""On-demand collection queue: dedupe, exactly-once claim, honest states."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collection_queue as Q  # noqa: E402


@pytest.fixture(autouse=True)
def queue_db(monkeypatch, tmp_path):
    monkeypatch.setenv("COLLECTION_QUEUE_DB", str(tmp_path / "queue.sqlite3"))


def test_enqueue_dedupes_and_validates():
    assert Q.enqueue("barcode", "7290000072753")["state"] == "collecting"
    assert Q.enqueue("barcode", "7290000072753")["state"] == "collecting"
    assert Q.stats()["depth"] == 1  # a hundred scans are one request
    assert Q.enqueue("barcode", "not-a-barcode")["state"] == "invalid"
    assert Q.enqueue("term", "x")["state"] == "invalid"
    assert Q.enqueue("term", "  Quinoa   Flakes ")["state"] == "collecting"
    assert Q.enqueue("term", "quinoa flakes")["state"] == "collecting"
    assert Q.stats()["depth"] == 2


def test_process_ready_then_fresh_enqueue_is_ready():
    Q.enqueue("barcode", "7290000072753")
    seen = []
    out = Q.process_next(lambda bc: seen.append(bc) or "ready", lambda t: "ready")
    assert out == {"key": "barcode:7290000072753", "state": "ready"}
    assert seen == [7290000072753]
    assert Q.enqueue("barcode", "7290000072753")["state"] == "ready"
    assert Q.process_next(lambda bc: "ready", lambda t: "ready") is None


def test_not_found_only_after_collection_and_cooldown():
    Q.enqueue("term", "zzz-no-such-product")
    out = Q.process_next(lambda bc: "ready", lambda t: "not_found")
    assert out["state"] == "not_found"
    assert Q.enqueue("term", "zzz-no-such-product")["state"] == "not_found"
    assert Q.stats()["depth"] == 0


def test_upstream_failure_retries_then_fails_never_not_found():
    Q.enqueue("barcode", "7290000000001")

    def boom(bc):
        raise RuntimeError("upstream 504")

    now = 1_000_000.0
    # Backdate creation so the claim is due at the synthetic clock.
    import sqlite3, os
    conn = sqlite3.connect(os.environ["COLLECTION_QUEUE_DB"])
    conn.execute("UPDATE requests SET created_at=?, updated_at=?", (now - 10, now - 10))
    conn.commit(); conn.close()
    for attempt in range(Q.MAX_ATTEMPTS):
        out = Q.process_next(boom, lambda t: "ready", now=now)
        now += 10_000  # past any backoff
    assert out["state"] == "failed"
    assert Q.status("barcode", "7290000000001")["state"] == "failed"
    # A later scan requeues a failed request instead of dead-ending.
    assert Q.enqueue("barcode", "7290000000001")["state"] == "collecting"


def test_stale_claim_is_recovered():
    Q.enqueue("term", "טחינה גולמית")
    import sqlite3, os, time
    conn = sqlite3.connect(os.environ["COLLECTION_QUEUE_DB"])
    conn.execute(
        "UPDATE requests SET state='collecting', attempts=1, updated_at=?",
        (time.time() - Q.STALE_CLAIM_SEC - 60,),
    )
    conn.commit(); conn.close()
    out = Q.process_next(lambda bc: "ready", lambda t: "ready")
    assert out["state"] == "ready"
