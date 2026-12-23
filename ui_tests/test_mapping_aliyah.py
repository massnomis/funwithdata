"""Mapping Aliyah (founding years), ALIYAH_URL, default port 8740."""

from __future__ import annotations

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    click_slider_track,
    multi_remove_first,
    open_app,
    open_sidebar_if_closed,
    require_up,
    site_url,
    toggle,
    type_into,
)


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("ALIYAH_URL"), "mapping aliyah")


@pytest.mark.parametrize("query", ["Haifa", "חיפה", "تلفيت"])
def test_search_place_names(page, vp, base, query):
    open_app(page, base + "/")
    type_into(page, "Find a place", query)
    assert_clean(page, vp)


def test_area_and_kind_filters(page, vp, base):
    open_app(page, base + "/")
    open_sidebar_if_closed(page)
    multi_remove_first(page, "Kind of place")  # every kind is on by default; drop one
    assert_clean(page, vp)
    multi_remove_first(page, "Area")
    assert_clean(page, vp)
    assert_clean(page, vp)


def test_year_slider_and_toggle(page, vp, base):
    open_app(page, base + "/")
    open_sidebar_if_closed(page)
    click_slider_track(page, 0, 0.3)  # move the founded-between range
    assert_clean(page, vp)
    toggle(page, "Show places with no recorded year")
    assert_clean(page, vp)


def test_map_renders(page, vp, base):
    open_app(page, base + "/")
    assert_clean(page, vp)
    page.wait_for_timeout(1500)
    assert page.locator("iframe, canvas, svg.main-svg, .leaflet-container").count() >= 1, (
        "no map on page"
    )


def test_links_and_preview(page, vp, base):
    open_app(page, base + "/")
    assert_links_answer(page, base)
    page.goto(base + "/", wait_until="domcontentloaded")
    assert_link_preview(page)
