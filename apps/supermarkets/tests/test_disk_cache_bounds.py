"""Disk cache bounds and the price-age label a visitor can see."""

import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402

DAY = 86400.0


def _write(folder: Path, name: str, size: int, age_days: float, now: float) -> Path:
    path = folder / name
    path.write_bytes(b"x" * size)
    stamp = now - age_days * DAY
    os.utime(path, (stamp, stamp))
    return path


def test_prune_deletes_old_search_and_xchain_but_never_other_files(tmp_path, monkeypatch):
    now = time.time()
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    old_search = _write(tmp_path, "search_abc.json", 10, 40, now)
    old_xchain = _write(tmp_path, "xchain_123.json", 10, 31, now)
    fresh = _write(tmp_path, "xchain_456.json", 10, 1, now)
    keep = _write(tmp_path, "chains.json", 10, 90, now)
    lock = _write(tmp_path, ".alerts.lock", 10, 90, now)
    tmp = _write(tmp_path, "xchain_789.json.1.2.tmp", 10, 90, now)

    out = data.prune_disk_cache(now=now)

    assert not old_search.exists() and not old_xchain.exists()
    assert fresh.exists() and keep.exists() and lock.exists() and tmp.exists()
    assert out["deleted"] == 2
    assert out["bytes_after"] <= out["bytes_before"]


def test_prune_enforces_size_budget_oldest_first_and_spares_fresh(tmp_path, monkeypatch):
    now = time.time()
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    oldest = _write(tmp_path, "xchain_1.json", 1000, 10, now)
    middle = _write(tmp_path, "search_a.json", 1000, 5, now)
    fresh = _write(tmp_path, "xchain_2.json", 1000, 0.1, now)

    out = data.prune_disk_cache(now=now, max_bytes=1500, max_age_days=365)

    assert not oldest.exists() and not middle.exists()
    assert fresh.exists()  # never evict a just-collected answer to meet the budget
    assert out["bytes_after"] == 1000


def test_prune_refuses_in_read_only_mode(tmp_path, monkeypatch):
    now = time.time()
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(data, "READ_ONLY_CACHE", True)
    old = _write(tmp_path, "search_old.json", 10, 90, now)

    out = data.prune_disk_cache(now=now)

    assert old.exists()
    assert out["deleted"] == 0


def test_price_age_label_names_median_live_feed_and_counts_stale_tail(monkeypatch):
    chains = pd.DataFrame(
        {
            "is_live": [True, True, False],
            "feed_at": pd.to_datetime(
                [
                    pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3),
                    pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2),
                    pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30),
                ]
            ),
        }
    )
    data._publish_chain_freshness(chains)
    label = data.price_age_label()
    assert "Median chain feed" in label
    assert "1 of 2 live feeds are over 36h old" in label
    assert "out of date" in label
    assert "7 days" in label


def test_price_age_label_says_unknown_before_any_feed_is_seen(monkeypatch):
    monkeypatch.setattr(data, "_median_live_feed_at", None)
    assert "unknown" in data.price_age_label()
