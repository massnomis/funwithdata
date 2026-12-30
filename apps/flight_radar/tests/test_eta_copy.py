"""Time-to-land copy: says it is an estimate and on what basis, and is not
offered for snapshot positions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trust  # noqa: E402

APP = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")


def test_live_eta_states_estimate_and_basis():
    assert trust.eta_text(12, snapshot=False) == (
        "roughly 12 min to land (estimate: straight-line distance at current speed)"
    )


def test_snapshot_positions_get_no_eta():
    assert trust.eta_text(12, snapshot=True) == ""


def test_unknown_eta_says_nothing():
    assert trust.eta_text(None, snapshot=False) == ""
    assert trust.eta_text(float("nan"), snapshot=False) == ""


def test_card_uses_the_shared_wording():
    assert "trust.eta_text(" in APP
    assert "min to land" not in APP


def test_board_caption_names_source_and_does_not_promise_the_expected_time():
    assert "Israel Airports Authority, data.gov.il" in trust.BOARD_CAPTION
    assert "can still change" in trust.BOARD_CAPTION
    assert "last-update time is UNKNOWN" in trust.BOARD_CAPTION
    assert "st.caption(trust.BOARD_CAPTION)" in APP
