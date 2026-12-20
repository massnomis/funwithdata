"""Shared basket links: quantities stay inside the basket's limits."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nav  # noqa: E402


def test_round_trip_keeps_quantities():
    item = nav._norm({"kind": "produce", "key": next(iter(nav.PRODUCE_BY_KEY)), "qty": 2.5})
    back = nav.decode(nav.encode([item]))
    assert back and back[0]["qty"] == 2.5


def test_bad_quantities_are_replaced_or_clamped():
    assert nav._qty("nan") == 1.0
    assert nav._qty("inf") == 1.0
    assert nav._qty("-inf") == 1.0
    assert nav._qty("abc") == 1.0
    assert nav._qty(None) == 1.0
    assert nav._qty(0) == 1.0  # the old `or 1` rule, kept
    assert nav._qty(1e300) == nav.QTY_MAX
    assert nav._qty(0.01) == nav.QTY_MIN


def test_shared_link_with_nan_quantity_decodes_to_a_sane_line():
    key = next(iter(nav.PRODUCE_BY_KEY))
    link = f"f|{key}|nan"
    out = nav.decode(link)
    assert out and out[0]["qty"] == 1.0
