from pathlib import Path

import longrun
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_legend_without_cut_points_does_not_crash():
    assert "not enough data" in longrun.legend_html([], "₪ per m²")
    assert longrun.legend_html([1.0, 2.0, 3.0, 4.0], "₪").count("background:rgb") == len(
        longrun.PALETTE
    )


def test_colour_bins_are_monotonic():
    cuts = longrun.bins_for(pd.Series(range(100)))
    low = longrun.colour_for(1, cuts)
    high = longrun.colour_for(99, cuts)
    assert low != high
    assert longrun.colour_for(float("nan"), cuts) == [138, 138, 138, 255]  # solid grey
    assert low[3] == high[3] == 255 and low[:3] == [15, 122, 69] and high[:3] == [214, 59, 59]
    legend = longrun.legend_html(cuts, "₪")
    assert "cheaper" in legend and "dearer" in legend and "grey = no data" in legend


def test_year_view_applies_threshold_and_district():
    table = pd.DataFrame(
        {
            "settlement_code": ["1", "2", "3"],
            "year": [2025, 2025, 2024],
            "clean_sales": [10, 2, 10],
            "district": ["צפון", "צפון", "מרכז"],
        }
    )
    view = longrun.year_view(table, 2025, 5, ["צפון"])
    assert view["settlement_code"].tolist() == ["1"]


@pytest.mark.skipif(
    not (ROOT / "history_data" / "audit.json").exists(), reason="pipeline output not built yet"
)
def test_longrun_tab_renders_without_exception():
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\nimport longrun\nlongrun.render()",
        default_timeout=60,
    ).run()
    assert not at.exception
    assert len(at.tabs) == 5
