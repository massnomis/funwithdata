"""One colour domain per map view; deal pagination completeness and dedupe."""

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import colors
import over_deals as O


def test_same_value_same_colour_across_subsets():
    """Covered polygons, uncovered dots and the legend share one domain."""
    covered = pd.Series([10_000.0, 12_000.0, 14_000.0])
    dots = pd.Series([40_000.0, 45_000.0])
    dom = colors.domain(pd.concat([covered, dots]))
    poly = colors.scale(covered, domain=dom)
    dot = colors.scale(dots, domain=dom)
    # 14k is the top of the covered subset but must not get the top colour.
    assert poly[2] != dot[1]
    assert poly[2][0] < dot[1][0]  # greener/less red than the genuinely high value
    stops = colors.legend_stops(pd.concat([covered, dots]), domain=dom)
    assert stops[0][0] == pytest.approx(dom[0])
    assert stops[-1][0] == pytest.approx(dom[1])


def test_scale_without_domain_unchanged_for_single_layer_maps():
    vals = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    assert colors.scale(vals) == colors.scale(vals, domain=colors.domain(vals))


class Resp:
    def __init__(self, body):
        self.status_code, self._body, self.headers = 200, body, {}

    def json(self):
        return self._body


def _row(day="2024-03-01", amount=1.0):
    return {"date": day, "amount": amount, "settlement": "X", "addresses": ["a"]}


def test_fetch_window_raises_on_empty_mid_page():
    class Sess:
        headers = {}

        def get(self, url, params, timeout):
            if params["offset"] == 0:
                return Resp({"total": 3, "data": [_row(), _row(amount=2.0)]})
            return Resp({"total": 3, "data": []})  # page vanishes mid-pagination

    with pytest.raises(O.Stop):
        O.fetch_window(Sess(), date(2024, 3, 1), date(2024, 3, 7), sleep=lambda s: None)


def test_fetch_window_raises_when_total_changes():
    class Sess:
        headers = {}

        def get(self, url, params, timeout):
            if params["offset"] == 0:
                return Resp({"total": 3, "data": [_row(), _row(amount=2.0)]})
            return Resp({"total": 2, "data": [_row(amount=3.0)]})

    with pytest.raises(O.Stop):
        O.fetch_window(Sess(), date(2024, 3, 1), date(2024, 3, 7), sleep=lambda s: None)


def test_store_replaces_same_dates_instead_of_doubling(tmp_path):
    conn = sqlite3.connect(tmp_path / "d.sqlite")
    O.ensure_schema(conn)
    rows = [_row(), _row(amount=2.0)]
    O.store(conn, date(2024, 3, 1), date(2024, 3, 7), rows)
    O.store(conn, date(2024, 3, 1), date(2024, 3, 7), rows)  # overlapping rerun
    assert conn.execute("SELECT COUNT(*) FROM deals").fetchone()[0] == 2
    fetched, total = conn.execute(
        "SELECT rows, total FROM deal_windows WHERE start='2024-03-01'"
    ).fetchone()
    assert (fetched, total) == (2, 2)
