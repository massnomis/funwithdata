"""Israel Property Prices (nadlan), NADLAN_URL, default port 8760. Every tab is visited."""

from __future__ import annotations

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    multi_pick,
    open_app,
    pick_option,
    require_up,
    site_url,
    tab_exact,
    type_into,
    wait_streamlit,
)

SECTIONS = {
    "Map & rankings": ["Map", "Rankings", "Place explorer", "Compare towns", "Extra room cost"],
    "Market data": [
        "Urban renewal",
        "Discounted lotteries",
        "Resale deals",
        "Long-run history",
        "Neighbourhoods",
        "Sales breakdown",
    ],
    "Pro & tools": ["Pro analysis", "Look up a property", "Land tenders", "National index (CBS)"],
    "About": [],
}


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("NADLAN_URL"), "nadlan")


def test_home_renders(page, vp, base):
    open_app(page, base + "/")
    assert_clean(page, vp)


def test_every_tab(page, vp, base):
    open_app(page, base + "/")
    for section, subs in SECTIONS.items():
        tab_exact(page, section)
        assert_clean(page, vp)
        for sub in subs:
            tab_exact(page, sub)
            assert_clean(page, vp)


def test_search_town_english_and_hebrew(page, vp, base):
    open_app(page, base + "/")
    pick_option(page, "Look up one place", "Haifa")
    assert_clean(page, vp)
    pick_option(page, "Look up one place", "חיפה")
    assert_clean(page, vp)


def test_neighbourhood_pick(page, vp, base):
    open_app(page, base + "/")
    tab_exact(page, "Market data")
    tab_exact(page, "Neighbourhoods")
    # This tab filters by town; pick one, then the neighbourhood list must still render.
    multi_pick(page, "Towns (none selected = all towns)", "Tel Aviv")
    assert_clean(page, vp)


def test_parcel_map_and_property_lookup(page, vp, base):
    open_app(page, base + "/")
    tab_exact(page, "Pro & tools")
    tab_exact(page, "Look up a property")
    type_into(page, "Town (Hebrew)", "תל אביב יפו", submit=False)
    type_into(page, "Street (Hebrew)", "דיזנגוף", submit=False)
    type_into(page, "Number", "50", submit=True)
    assert_clean(page, vp)


def test_long_run_history_slider(page, vp, base):
    open_app(page, base + "/")
    tab_exact(page, "Market data")
    tab_exact(page, "Long-run history")
    sl = page.locator(
        '[role="tabpanel"]:visible [data-testid="stSelectSlider"], '
        '[role="tabpanel"]:visible [data-testid="stSlider"]'
    ).first
    sl.wait_for(timeout=30_000)
    sl.scroll_into_view_if_needed()
    box = sl.bounding_box()
    sl.click(position={"x": box["width"] * 0.25, "y": box["height"] / 2})
    wait_streamlit(page)
    assert_clean(page, vp)


def test_rankings_csv_download(page, vp, base):
    open_app(page, base + "/")
    tab_exact(page, "Map & rankings")
    tab_exact(page, "Rankings")
    with page.expect_download(timeout=60_000) as info:
        page.get_by_role("button", name="Download CSV").first.click()
    download = info.value
    path = download.path()
    assert path and download.suggested_filename.endswith(".csv"), "no CSV downloaded"
    import os

    assert os.path.getsize(path) > 100, "CSV looks empty"
    assert_clean(page, vp)


def test_links_and_preview(page, vp, base):
    open_app(page, base + "/")
    assert_links_answer(page, base)
    page.goto(base + "/", wait_until="domcontentloaded")
    assert_link_preview(page)


def test_pro_and_tools_tab(page, vp, base):
    """Pro & tools: every sub-tab (pro analysis, property lookup, land tenders, CBS index)."""
    open_app(page, base + "/")
    tab_exact(page, "Pro & tools")
    assert_clean(page, vp)
    for sub in SECTIONS["Pro & tools"]:
        tab_exact(page, sub)
        assert_clean(page, vp)
