"""Day-of-week produce patterns: measured, thresholded, never guessed."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import weekday as W  # noqa: E402


def _history(weekend_price=10.6, early_price=10.0, weeks=6, items=10):
    rows = []
    start = pd.Timestamp("2026-01-05")  # a Monday
    for w in range(weeks):
        for dow, price in [(0, early_price), (1, early_price), (4, weekend_price), (5, weekend_price)]:
            day = start + pd.Timedelta(days=w * 7 + dow)
            for i in range(items):
                rows.append(
                    {"date": day, "item": f"item{i}|kg", "chain_id": "c1", "price": price}
                )
    return pd.DataFrame(rows)


def test_weekend_effect_measured():
    eff = W.weekend_effect(_history())
    assert len(eff) == 1
    assert abs(eff.iloc[0]["weekend_pct"] - 6.0) < 0.01
    assert eff.iloc[0]["items"] == 10
    assert eff.iloc[0]["weeks"] == 6


def test_thin_evidence_returns_nothing():
    assert W.weekend_effect(_history(weeks=1)).empty
    assert W.weekend_effect(_history(items=3)).empty
    assert W.weekend_effect(pd.DataFrame(columns=["date", "item", "chain_id", "price"])).empty


def test_rotating_thin_items_do_not_pass():
    # Each item seen once per side, rotating across weeks: no item has
    # enough distinct days, so no chain effect may be reported.
    rows = []
    start = pd.Timestamp("2026-01-05")
    for w in range(8):
        for dow, price in [(0, 10.0), (4, 11.0)]:
            rows.append(
                {
                    "date": start + pd.Timedelta(days=w * 7 + dow),
                    "item": f"item{w}|kg",
                    "chain_id": "c1",
                    "price": price,
                }
            )
    assert W.weekend_effect(pd.DataFrame(rows)).empty


def test_note_only_when_big_enough():
    eff = W.weekend_effect(_history())
    note = W.note_for_chain(eff, "c1", "Tiv Taam")
    assert note and "6.0% more" in note and "produce only" in note
    flat = W.weekend_effect(_history(weekend_price=10.05))
    assert W.note_for_chain(flat, "c1", "Tiv Taam") is None
    assert W.note_for_chain(eff, "other", "Shufersal") is None


def test_load_chain_history_skips_rebuilt_and_old(tmp_path):
    hist = {
        "2026-01-05": {"tomato|kg": {"typical": 10, "chains": {"c1": 9.0}}},
        "2026-01-06": {"tomato|kg": {"typical": 10, "rebuilt": True, "chains": {"c1": 99.0}}},
        "2026-01-07": {"tomato|kg": {"typical": 10}},  # old snapshot, no chains
    }
    path = tmp_path / "produce_history.json"
    path.write_text(json.dumps(hist))
    df = W.load_chain_history(str(path))
    assert len(df) == 1 and df.iloc[0]["price"] == 9.0
    assert W.load_chain_history(str(tmp_path / "missing.json")).empty
