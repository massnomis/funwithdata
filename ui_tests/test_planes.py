"""Sky over Israel (planes), PLANES_URL, default port 8750. A static page with a server behind it."""

from __future__ import annotations

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    open_static,
    require_up,
    site_url,
)


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("PLANES_URL"), "planes")


def test_page_loads_with_map_and_lists(page, vp, base):
    open_static(page, base + "/")
    assert_clean(page, vp)
    page.locator("#map").wait_for(timeout=30_000)
    assert page.locator("#inbound").count() == 1
    assert page.locator("#fleets-body").count() == 1 or page.locator("#fleet").count() == 1


def test_find_box_answers(page, vp, base):
    open_static(page, base + "/")
    find = page.locator("#find")
    find.fill("HFA851")
    find.press("Enter")
    page.wait_for_timeout(1500)
    assert_clean(page, vp)
    find.fill("")
    find.fill("4X")
    find.press("Enter")
    page.wait_for_timeout(1500)
    assert_clean(page, vp)


def test_fleet_sort_changes(page, vp, base):
    open_static(page, base + "/")
    for value in ["label", "kind", "count"]:
        page.locator("#fleet-sort").select_option(value)
        page.wait_for_timeout(600)
        assert_clean(page, vp)


def test_inbound_and_view_sort(page, vp, base):
    open_static(page, base + "/")
    page.locator("#view-sort").select_option("airline")
    page.wait_for_timeout(600)
    assert_clean(page, vp)
    page.locator("#fleet-kind").select_option("airline")
    page.wait_for_timeout(600)
    assert_clean(page, vp)


def test_links_and_preview(page, vp, base):
    open_static(page, base + "/")
    assert_links_answer(page, base)
    assert_link_preview(page)
