"""The Basket page with an empty basket still shows Sales near you, with the aisle
best sellers once an aisle is picked. Renders the real page (see _empty_basket_page.py)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

HELPER = str(Path(__file__).with_name("_empty_basket_page.py"))


@pytest.fixture
def snapshot_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AISLE_TEST_DIR", str(tmp_path))
    return tmp_path


def _page_text(at) -> list[str]:
    return [m.value for m in at.markdown] + [i.value for i in at.info]


def test_empty_basket_shows_sales_near_you_and_the_empty_note(snapshot_dir):
    at = AppTest.from_file(HELPER, default_timeout=120).run()
    assert not at.exception
    assert any("Your basket is empty" in t for t in _page_text(at))
    assert any("Sales near you" in t for t in _page_text(at))
    assert any("pick an aisle" in i.value for i in at.info)
    assert not at.dataframe  # nothing to show until an aisle is picked


def test_empty_basket_with_an_aisle_reads_the_snapshot_without_the_chains(
    snapshot_dir, monkeypatch
):
    monkeypatch.setenv("BUILD_SNAPSHOT", "1")
    at = AppTest.from_file(HELPER, default_timeout=120).run()
    assert not at.exception
    at.multiselect(key="bk_sale_aisles").set_value(["dairy"]).run()
    assert not at.exception  # the helper would have raised if the chains were called
    assert not any("being prepared" in i.value for i in at.info)
    assert len(at.dataframe) == 1
    rows = at.dataframe[0].value
    assert {"item", "store", "price", "usual", "saves"}.issubset(rows.columns)
    assert len(rows) >= 1 and rows["item"].str.contains("חלב").all()
    assert (rows["saves"] > 0).all()
    assert any("Prepared" in c.value for c in at.caption)


def test_empty_basket_with_an_unprepared_aisle_says_so_and_shows_no_table(
    snapshot_dir, monkeypatch
):
    monkeypatch.delenv("BUILD_SNAPSHOT", raising=False)
    at = AppTest.from_file(HELPER, default_timeout=120).run()
    at.multiselect(key="bk_sale_aisles").set_value(["dairy"]).run()
    assert not at.exception
    assert any("being prepared" in i.value for i in at.info)
    assert not at.dataframe
