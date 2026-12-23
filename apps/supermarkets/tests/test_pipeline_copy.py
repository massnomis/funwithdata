"""The pipeline status: a slow service falls back to the copy saved on the last good answer."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
from osm_client import OSMError  # noqa: E402


def _status(hours_ago: float) -> dict:
    last = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours_ago)).isoformat()
    return {
        "status": "healthy",
        "lastOverallUpdate": last,
        "totalChains": 1,
        "chainStatuses": [
            {"chainId": "c1", "lastUpdate": last, "hoursSinceUpdate": hours_ago, "storeCount": 5}
        ],
    }


class FakeClient:
    def __init__(self, answer):
        self.answer = answer

    def pipeline(self):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    return tmp_path


def _fresh_pipeline_raw() -> dict:
    # The cache wrapper is bypassed so each test sees the function's own behaviour.
    return data._pipeline_raw.__wrapped__()


def test_live_answer_is_served_and_saved(cache_dir, monkeypatch):
    answer = _status(2)
    monkeypatch.setattr(data, "client", lambda: FakeClient(answer))

    raw = _fresh_pipeline_raw()

    assert raw == answer
    assert "_saved_at" not in raw
    assert (cache_dir / data.PIPELINE_COPY).exists()


def test_slow_service_falls_back_to_the_saved_copy(cache_dir, monkeypatch):
    saved = _status(2)
    monkeypatch.setattr(data, "client", lambda: FakeClient(saved))
    _fresh_pipeline_raw()

    monkeypatch.setattr(data, "client", lambda: FakeClient(OSMError("HTTP 504", status=504)))
    raw = _fresh_pipeline_raw()

    assert raw["chainStatuses"] == saved["chainStatuses"]
    assert raw["status"] == "healthy"
    assert raw["_saved_at"]


def test_slow_service_with_no_copy_still_raises(cache_dir, monkeypatch):
    monkeypatch.setattr(data, "client", lambda: FakeClient(OSMError("HTTP 504", status=504)))

    with pytest.raises(OSMError):
        _fresh_pipeline_raw()


def test_saved_copy_ages_are_counted_from_now(cache_dir, monkeypatch):
    # Saved 10 hours ago about a feed whose newest file is 10 hours old: the page must say 10 h,
    # not the figure that was current when the copy was taken.
    monkeypatch.setattr(data, "client", lambda: FakeClient(_status(10)))
    _fresh_pipeline_raw()
    monkeypatch.setattr(data, "client", lambda: FakeClient(OSMError("HTTP 504", status=504)))

    copy = _fresh_pipeline_raw()
    copy["_saved_at"] = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=3)).isoformat()
    monkeypatch.setattr(data, "_pipeline_raw", lambda: copy)
    chains = pd.DataFrame(
        {
            "chain_id": ["c1"],
            "banner": ["Test banner"],
            "brand": ["Test brand"],
            "listings": [0],
            "is_live": [True],
            "is_real": [True],
        }
    )
    monkeypatch.setattr(data, "chains_df", lambda: chains)

    _, feeds = data.pipeline()

    assert feeds.loc[0, "hours"] == pytest.approx(10, abs=0.1)


def test_overview_does_not_call_the_pipeline_clock_price_freshness():
    text = ROOT.joinpath("views/overview.py").read_text(encoding="utf-8")
    assert '"Pipeline last ran"' in text
    assert '"Prices last updated"' not in text
    assert "pipeline's own clock, not how old the chains' prices are" in text
    assert "each chain's feed age is" in text
