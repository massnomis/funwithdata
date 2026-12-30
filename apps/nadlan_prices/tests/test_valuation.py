import math

import pytest
import valuation

TLV = {"code": 5000, "size": 80, "rooms": 3, "built": 2000}


def test_tel_aviv_example():
    got = valuation.estimate(valuation.load(), **TLV)
    assert got["mid"] == pytest.approx(4_004_000, rel=0.01)
    assert got["basis"] == "town"
    assert got["low"] == pytest.approx(got["mid"] * math.exp(-0.269))
    assert got["high"] == pytest.approx(got["mid"] * math.exp(0.269))


def test_smaller_town_uses_district_fallback():
    got = valuation.estimate(valuation.load(), **{**TLV, "code": 472})  # Abu Ghosh
    assert got["basis"] == "district"
    assert got["district"] == "Jerusalem"
    assert got["mid"] == pytest.approx(2_055_000, rel=0.01)


def test_newer_than_reference_year_is_not_a_premium():
    model = valuation.load()
    assert valuation.estimate(model, **{**TLV, "built": 2029}) == valuation.estimate(model, **{**TLV, "built": 2026})


@pytest.mark.parametrize("bad", [{"code": 1}, {"size": 0}, {"rooms": 0}, {"built": 1700}, {"size": float("nan")}])
def test_bad_input_gives_no_figure(bad):
    assert valuation.estimate(valuation.load(), **{**TLV, **bad}) is None


def test_page_section_shows_estimate_and_honest_label():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("import valuation\nvaluation.render()", default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "not an appraisal" in text and "לא שמאות" in text
    assert "Likely range" in text
