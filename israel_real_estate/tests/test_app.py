from pathlib import Path

import app
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_colour_bins_are_monotonic():
    cuts = app.bins_for(pd.Series(range(100)))
    low = app.colour_for(1, cuts)
    high = app.colour_for(99, cuts)
    assert low != high
    assert app.colour_for(float("nan"), cuts)[:3] == [180, 180, 180]


def test_year_view_applies_threshold_and_district():
    table = pd.DataFrame(
        {
            "settlement_code": ["1", "2", "3"],
            "year": [2025, 2025, 2024],
            "clean_sales": [10, 2, 10],
            "district": ["צפון", "צפון", "מרכז"],
        }
    )
    view = app.year_view(table, 2025, 5, ["צפון"])
    assert view["settlement_code"].tolist() == ["1"]


@pytest.mark.skipif(
    not (ROOT / "data" / "audit.json").exists(), reason="pipeline output not built yet"
)
def test_app_renders_without_exception():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) == 6


def test_legend_without_cut_points_does_not_crash():
    assert "not enough data" in app.legend_html([], "₪ per m²")
    assert app.legend_html([1.0, 2.0, 3.0, 4.0], "₪").count("background:rgb") == len(app.PALETTE)
