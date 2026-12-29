"""A feed dated in the future must not read as fresh.

A bad upstream timestamp (or a cache file restored with a future mtime)
used to pass every freshness check: `ago()` said "just now", the chain
counted as live, the median feed could sit in the future, and a disk copy
stamped ahead of now never aged past its TTL. Small clock skew (and a
naive Israel-local time read as UTC, +2/+3 h) is tolerated; anything
further ahead is unknown, never fresh.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import data  # noqa: E402
import freshness  # noqa: E402


def _chain(chain_id, observed_hours_ago):
    now = pd.Timestamp.now(tz="UTC")
    return {
        "chain": {
            "id": f"c{chain_id}",
            "chainCode": 7290000000000 + chain_id,
            "subChainCode": 0,
            "chainName": f"Chain {chain_id}",
            "subChainName": "",
            "observedAt": (now - pd.Timedelta(hours=observed_hours_ago)).isoformat(),
        },
        "statistics": {"storeCount": 2, "currentProductListings": 1000},
        "stores": [
            {
                "id": f"s{chain_id}",
                "storeNumber": 1,
                "storeName": "Store 1",
                "address": {"storeAddress": "1 Main", "city": "תל אביב - יפו"},
                "lastObservedAt": now.isoformat(),
            }
        ],
    }


@pytest.fixture()
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(freshness, "publish", lambda *args: None)
    data._frames_cache.clear()
    yield tmp_path
    data._frames_cache.clear()


def _write_pipeline(cache_dir, ages_hours):
    now = pd.Timestamp.now(tz="UTC")
    rows = [
        {
            "chainId": f"c{chain_id}",
            "lastUpdate": (now - pd.Timedelta(hours=age)).isoformat(),
        }
        for chain_id, age in ages_hours.items()
    ]
    (cache_dir / "pipeline.json").write_text(
        json.dumps({"saved_at": now.isoformat(), "raw": {"chainStatuses": rows}}),
        encoding="utf-8",
    )


def test_future_pipeline_time_falls_back_to_observed_at(cache_dir, monkeypatch):
    # c1: pipeline says the file lands in 3 days, observed 200 h ago ->
    # the future stamp is not proof of life; not live.
    # c2: pipeline 3 days ahead, observed 2 h ago -> live on observedAt.
    # c3: pipeline 2 h ahead (skew / naive local) -> still counted live.
    raw = [_chain(1, 200), _chain(2, 2), _chain(3, 200)]
    _write_pipeline(cache_dir, {1: -72, 2: -72, 3: -2})
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)

    chains, _stores = data._chains_and_stores()

    live = dict(zip(chains["chain_id"], chains["is_live"], strict=True))
    assert live == {"c1": False, "c2": True, "c3": True}
    feed_at = dict(zip(chains["chain_id"], chains["feed_at"], strict=True))
    now = pd.Timestamp.now(tz="UTC")
    assert (now - feed_at["c1"]).total_seconds() / 3600 == pytest.approx(200, abs=0.1)
    assert (now - feed_at["c2"]).total_seconds() / 3600 == pytest.approx(2, abs=0.1)


def test_ago_says_unknown_for_a_future_stamp():
    now = pd.Timestamp.now(tz="UTC")
    assert data.ago(now + pd.Timedelta(days=3)) == "unknown"
    assert data.ago(now + pd.Timedelta(minutes=5)) == "just now"
    assert data.ago(now - pd.Timedelta(hours=5)) == "5 h ago"


def test_median_freshness_ignores_future_feeds(cache_dir, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    chains = pd.DataFrame(
        {
            "is_live": [True, True, True],
            "feed_at": pd.to_datetime(
                [
                    now - pd.Timedelta(hours=10),
                    now - pd.Timedelta(hours=20),
                    now + pd.Timedelta(days=30),
                ]
            ),
        }
    )
    published = {}
    monkeypatch.setattr(
        freshness,
        "publish",
        lambda at, note, stale_after_s: published.update(at=at, note=note),
    )

    data._publish_chain_freshness(chains)

    age_h = (now - pd.Timestamp(published["at"])).total_seconds() / 3600
    assert age_h == pytest.approx(15, abs=0.1)
    assert "median of 2 live chain feeds" in published["note"]
    assert "just now" not in data.price_age_label()


def test_future_disk_copy_is_not_fresh_and_dates_as_unknown(cache_dir):
    path = cache_dir / "chains.json"
    path.write_text(json.dumps([{"chain": {}}]), encoding="utf-8")
    future = time.time() + 3 * 86400
    os.utime(path, (future, future))

    # Not usable as a fresh copy (so _with_disk refetches), and its fetch
    # time is unknown rather than three days from now.
    assert data._disk_read("chains.json", 3600) is None
    assert data.disk_fetched_at("chains.json") is None
    # Still there as a last-resort stale copy if the API is down.
    assert data._disk_read("chains.json", None) == [{"chain": {}}]
