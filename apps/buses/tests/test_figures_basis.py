"""Denominator wording and the collapsed map key on the live page.

The headline counts vehicles heard from in the last 5 minutes while the
figures below cover the last 10, so every figure must name its total and
window. The full operator/speed key starts collapsed behind one expander
so it does not wrap over a phone screen; the compact key over the map
carries the gist.
"""

from contextlib import contextmanager

import pandas as pd
from modes import live_traffic


def test_figures_basis_names_both_totals_and_windows():
    text = live_traffic.figures_basis(339, 315)
    assert "339" in text and "last 10 min" in text
    assert "315" in text and "last 5 min" in text
    assert "differ on purpose" in text


def test_figures_basis_same_total_says_so():
    text = live_traffic.figures_basis(315, 315)
    assert "same 315 vehicles as the headline" in text
    assert "last 5 min" in text


def test_figures_basis_stale_window_is_last_known():
    text = live_traffic.figures_basis(412, 0, stale=True, lookback_min=30)
    assert "412 last-known vehicles" in text
    assert "last 30 min window" in text
    assert "0 heard from in the last 5 min" in text


def test_basis_phrase_matches_figures_basis():
    assert live_traffic.basis_phrase(339) == (
        "the 339 vehicles heard from in the last 10 min"
    )
    assert live_traffic.basis_phrase(412, stale=True, lookback_min=20) == (
        "the 412 last-known vehicles in the last 20 min window"
    )


def test_map_key_full_legends_start_collapsed(monkeypatch):
    seen = {}

    @contextmanager
    def fake_expander(label, expanded=True):
        seen["label"] = label
        seen["expanded"] = expanded
        yield

    legends = []
    monkeypatch.setattr(live_traffic.st, "expander", fake_expander)
    monkeypatch.setattr(
        live_traffic, "legend", lambda title, items: legends.append((title, items))
    )
    monkeypatch.setattr(live_traffic.st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(live_traffic.st, "caption", lambda *a, **k: None)

    live_traffic._map_key(pd.DataFrame(), None, None)

    assert seen == {
        "label": "Map key — operator colours and speed sizes",
        "expanded": False,
    }
    assert [title for title, _ in legends] == ["Operator"]
    labels = [label for label, _, _ in legends[0][1]]
    assert "Egged" in labels and "Other operators" in labels


# Lane 4 coverage cases, merged into figures_basis (one subtitle, not two):
# the split between headline and figures totals must be named.
def test_figures_basis_states_the_tail_inside_the_denominator():
    note = live_traffic.figures_basis(339, 315, tail_n=24, older_n=0)
    assert "all 339 vehicles shown" in note
    assert "315 heard from in the last 5 min" in note
    assert "plus 24 last heard 5–10 min ago" in note


def test_figures_basis_names_older_vehicles_left_out():
    note = live_traffic.figures_basis(339, 315, tail_n=24, older_n=3)
    assert "3 not heard from in over 10 min are left out" in note


def test_figures_basis_no_tail_says_all_recent():
    note = live_traffic.figures_basis(315, 315, tail_n=0, older_n=0)
    assert "same 315 vehicles as the headline" in note
    assert "all heard from in the last 5 min" in note


def test_figures_basis_stale_includes_last_known_positions():
    note = live_traffic.figures_basis(
        342, 0, tail_n=24, older_n=318, stale=True, lookback_min=30
    )
    assert "all 342 last-known vehicles shown" in note
    assert "318 not heard from in over 10 min" in note
    assert "last known positions" in note
