"""Chains and Stores figures carry the price-age label where they stand.

Overview, Compare prices and Basket already date their figures with
data.price_age_label(); the Chains staples chart and the Store finder's
national price tiles relied on the footer alone. These source checks pin
the captions (and the README page list) so they cannot silently vanish.
"""

from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def test_chains_staples_chart_is_dated_with_its_sample():
    src = (APP / "views" / "chains.py").read_text()
    assert "of the 16 staples this banner carries" in src
    assert "D.price_age_label()" in src


def test_store_price_tiles_are_dated():
    src = (APP / "views" / "stores.py").read_text()
    assert "st.caption(D.price_age_label())" in src


def test_readme_lists_popular_items_and_freshness_page():
    readme = (APP / "README.md").read_text()
    assert "| Popular items |" in readme
    assert "widely stocked, not best-selling" in readme
    assert "| Data freshness |" in readme
