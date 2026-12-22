"""The Basket page with an empty basket still shows Sales near you, with the aisle
best sellers once an aisle is picked. Renders the real page (see _empty_basket_page.py)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

HELPER = str(Path(__file__).with_name("_empty_basket_page.py"))


def _page_text(at) -> list[str]:
    return [m.value for m in at.markdown] + [i.value for i in at.info]


def test_empty_basket_shows_sales_near_you_and_the_empty_note():
    at = AppTest.from_file(HELPER, default_timeout=120).run()
    assert not at.exception
    assert any("Your basket is empty" in t for t in _page_text(at))
    assert any("Sales near you" in t for t in _page_text(at))
    assert any("pick an aisle" in i.value for i in at.info)
    assert not at.dataframe  # nothing to show until an aisle is picked


def test_empty_basket_with_an_aisle_shows_its_best_sellers_sales():
    at = AppTest.from_file(HELPER, default_timeout=120).run()
    at.multiselect(key="bk_sale_aisles").set_value(["dairy"]).run()
    assert not at.exception
    assert len(at.dataframe) == 1
    rows = at.dataframe[0].value
    assert {"item", "store", "price", "usual", "saves"}.issubset(rows.columns)
    assert len(rows) >= 1 and rows["item"].str.contains("חלב").all()
    assert (rows["saves"] > 0).all()
