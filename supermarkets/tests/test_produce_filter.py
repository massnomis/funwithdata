import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import produce  # noqa: E402


def test_keep_fresh_keeps_fresh_records_and_logs_the_most_common_left_out(caplog):
    records = [
        {"key": "cucumber", "name": "מלפפון"},
        {"key": "cucumber", "name": "מלפפון במלח 7-9 560 גרם"},
        {"key": "cucumber", "name": "מלפפון במלח 7-9 560 גרם"},
        {"key": "eggplant", "name": "חציל במיונז 400 גרם"},
    ]
    with caplog.at_level(logging.INFO, logger="produce"):
        kept = produce._keep_fresh(records, "test")
    assert [r["name"] for r in kept] == ["מלפפון"]
    assert "kept 1, left out 3" in caplog.text
    assert "מלפפון במלח 7-9 560 גרם (×2)" in caplog.text


def test_keep_fresh_is_silent_when_nothing_is_left_out(caplog):
    records = [{"key": "cucumber", "name": "מלפפון"}]
    with caplog.at_level(logging.INFO, logger="produce"):
        kept = produce._keep_fresh(records, "test")
    assert kept == records
    assert "fresh filter" not in caplog.text


def _rows(chain, prices, key="radish", kind="packed"):
    return [
        {"key": key, "_kind": kind, "chain_id": chain, "price": p, "store_id": f"{chain}-{i}"}
        for i, p in enumerate(prices)
    ]


def test_typical_counts_each_chain_once_not_each_store():
    # Chain A has 20 stores at 19.75; B, C and D have one store each at 7.25.
    std = pd.DataFrame(
        _rows("A", [19.75] * 20) + _rows("B", [7.25]) + _rows("C", [7.25]) + _rows("D", [7.25])
    )
    out = produce._with_typical(std)
    assert (out["typical"] == 7.25).all()
    assert (out["_chains"] == 4).all()


def test_typical_is_kept_apart_by_pack_kind():
    std = pd.DataFrame(
        _rows("A", [7.25], kind="packed")
        + _rows("B", [6.0], kind="packed")
        + _rows("C", [5.5], kind="packed")
        + _rows("A", [14.0], kind="loose")
    )
    out = produce._with_typical(std)
    loose = out[out["_kind"] == "loose"]
    assert loose["typical"].iloc[0] == 14.0
    assert loose["_chains"].iloc[0] == 1
    assert out[out["_kind"] == "packed"]["typical"].iloc[0] == 6.0


def test_pack_kind_reads_loose_packed_and_weighed_names():
    assert produce._pack_kind("גזר תפזורת") == "loose"
    assert produce._pack_kind("ענב ירוק מחיר לפי משקל") == "loose"
    assert produce._pack_kind("מלפפון ארוז") == "packed"
    assert produce._pack_kind("פטריות שמפיניון 400 גרם") == "packed"
    assert produce._pack_kind('תמר מג\'הול 1 ק"ג') == "packed"
    assert produce._pack_kind("שום פנינה 200 גר") == "packed"
    assert produce._pack_kind("מלפפון") == "unmarked"
    assert produce._pack_kind("אוכמניות") == "unmarked"
