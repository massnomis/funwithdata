"""Feed age must come from the pipeline's lastUpdate, not observedAt.

Regression evidence (2026-12-26, live PC data): Rami Levy observedAt was
159 h old while its newest price file was 1 h old, so oldest-of-live
freshness reported the whole site 159 h stale; Osher Ad was excluded as
dead at 180 h observed while publishing 4 h earlier.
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


def _chain(chain_id, observed_hours_ago, listings=1000):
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
        "statistics": {"storeCount": 2, "currentProductListings": listings},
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


def test_pipeline_time_decides_live_not_observed_at(cache_dir, monkeypatch):
    # 1: observed 159 h ago, file 1 h ago -> live. 2: observed 180 h ago,
    # file 4 h ago -> live (was excluded). 3: no pipeline row, observed
    # 200 h ago -> fallback, not live. 4: file 119 h ago -> still live
    # under the 7-day inclusion rule.
    raw = [_chain(1, 159), _chain(2, 180), _chain(3, 200), _chain(4, 119)]
    _write_pipeline(cache_dir, {1: 1, 2: 4, 4: 119})
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)

    chains, _stores = data._chains_and_stores()

    live = dict(zip(chains["chain_id"], chains["is_live"], strict=True))
    assert live == {"c1": True, "c2": True, "c3": False, "c4": True}
    feed_age = {
        row.chain_id: (pd.Timestamp.now(tz="UTC") - row.feed_at).total_seconds() / 3600
        for row in chains.itertuples()
    }
    assert feed_age["c1"] == pytest.approx(1, abs=0.1)
    assert feed_age["c3"] == pytest.approx(200, abs=0.1)


def test_freshness_is_median_with_stale_tail_counted(cache_dir, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    chains = pd.DataFrame(
        {
            "is_live": [True, True, True, True, False],
            "feed_at": pd.to_datetime(
                [
                    now - pd.Timedelta(hours=1),
                    now - pd.Timedelta(hours=11),
                    now - pd.Timedelta(hours=13),
                    now - pd.Timedelta(hours=119),
                    now - pd.Timedelta(hours=500),
                ]
            ),
        }
    )
    published = {}
    monkeypatch.setattr(
        freshness,
        "publish",
        lambda at, note, stale_after_s: published.update(
            at=at, note=note, stale_after_s=stale_after_s
        ),
    )

    data._publish_chain_freshness(chains)

    # Median of 1/11/13/119 h is 12 h: inside the 36 h threshold, so one
    # silent small chain no longer marks the whole site stale.
    age_h = (now - pd.Timestamp(published["at"])).total_seconds() / 3600
    assert age_h == pytest.approx(12, abs=0.1)
    assert published["stale_after_s"] == 36 * 3600
    assert "median of 4 live chain feeds" in published["note"]
    assert "1 over 36h old, oldest 119h" in published["note"]


def test_missing_pipeline_copy_falls_back_to_observed_at(cache_dir, monkeypatch):
    raw = [_chain(1, 2), _chain(2, 200)]
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)

    chains, _stores = data._chains_and_stores()

    live = dict(zip(chains["chain_id"], chains["is_live"], strict=True))
    assert live == {"c1": True, "c2": False}


def test_stale_pipeline_copy_is_ignored(cache_dir, monkeypatch):
    # Pipeline endpoint stalled for days: its frozen lastUpdate must not
    # override a fresh observedAt and age every feed into not-live.
    raw = [_chain(1, 2)]
    _write_pipeline(cache_dir, {1: 200})
    old = time.time() - 48 * 3600
    os.utime(cache_dir / "pipeline.json", (old, old))
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)

    chains, _stores = data._chains_and_stores()

    assert bool(chains.iloc[0]["is_live"]) is True


def test_malformed_pipeline_copy_does_not_crash(cache_dir, monkeypatch):
    raw = [_chain(1, 2)]
    (cache_dir / "pipeline.json").write_text(
        json.dumps(
            {
                "raw": {
                    "chainStatuses": [
                        None,
                        "junk",
                        {"chainId": ["unhashable"], "lastUpdate": "2026-01-01"},
                        {"chainId": "c1", "lastUpdate": "not-a-date"},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)

    chains, _stores = data._chains_and_stores()

    assert bool(chains.iloc[0]["is_live"]) is True


def test_missing_listings_count_does_not_kill_every_chain(cache_dir, monkeypatch):
    # 2026-12-28 upstream dropped statistics.currentProductListings;
    # every chain read listings=0, none was live, baskets priced empty.
    raw = [_chain(1, 1)]
    del raw[0]["statistics"]["currentProductListings"]
    raw[0]["chain"]["pricesUpdatedAt"] = raw[0]["chain"]["observedAt"]
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)
    chains, _ = data._chains_and_stores()
    assert bool(chains.iloc[0]["is_live"]) is True


def test_tel_aviv_city_spelling_normalised(cache_dir, monkeypatch):
    raw = [_chain(1, 1)]
    monkeypatch.setattr(data, "_chains_raw", lambda: raw)
    _chains, stores = data._chains_and_stores()
    assert stores.iloc[0]["city"] == data.DEFAULT_TOWN
