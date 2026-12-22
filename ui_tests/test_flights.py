"""Sky Radar (flights), FLIGHTS_URL, default port 8770. Live feeds may be empty; only errors fail."""

from __future__ import annotations

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    click_tab_index,
    open_app,
    require_up,
    site_url,
    toggle,
    type_into,
    visible_tabs,
    visit_all_tabs,
    wait_streamlit,
    widget,
)


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("FLIGHTS_URL"), "flights")


def test_map_and_israeli_flights_tabs(page, vp, base):
    open_app(page, base + "/")
    assert_clean(page, vp)
    names = visit_all_tabs(page, vp)
    assert len(names) >= 6, f"expected six tabs, found {names}"


def test_toggles_flip_and_back(page, vp, base):
    open_app(page, base + "/")
    for label in ["Israeli only", "Routes", "Military aircraft"]:
        toggle(page, label)
        assert_clean(page, vp)
        toggle(page, label)
        assert_clean(page, vp)


def test_sort_and_search(page, vp, base):
    open_app(page, base + "/")
    click_tab_index(page, 2)  # Ben Gurion board
    assert_clean(page, vp)
    click_tab_index(page, 3)  # All aircraft: sort control lives here
    box = widget(page, "Sort by")
    if box.count():
        box.first.locator("input").first.click()
        page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        wait_streamlit(page)
    assert_clean(page, vp)
    open_app(page, base + "/")
    type_into(page, "Find a flight", "ELY")
    assert_clean(page, vp)


def test_links_and_preview(page, vp, base):
    open_app(page, base + "/")
    assert_links_answer(page, base)
    page.goto(base + "/", wait_until="domcontentloaded")
    assert_link_preview(page)
