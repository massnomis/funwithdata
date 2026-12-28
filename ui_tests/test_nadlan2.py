"""Nadlan 2 (median price per m2), NADLAN2_URL, default port 8785. Skipped when nothing listens there."""

from __future__ import annotations

import pytest
from ui_helpers import assert_clean, assert_links_answer, is_up, site_url


@pytest.fixture(scope="module")
def base():
    url = site_url("NADLAN2_URL")
    if not is_up(url):
        pytest.skip(f"nadlan2 is not running at {url}")
    return url


def test_nadlan2_renders(page, vp, base):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle", timeout=60_000)
    assert_clean(page, vp)
    assert_links_answer(page, base)


def test_category_menu(page, vp, base):
    """Explore / Tools / About & data, current page marked; phone menu names it."""
    page.goto(base + "/#/rankings", wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle", timeout=60_000)
    for group in ["Explore", "Tools", "About & data"]:
        assert page.locator("#main-nav .nav-title", has_text=group).count() == 1, group
    current = page.locator('#main-nav a[aria-current="page"]')
    assert current.count() == 1 and current.inner_text() == "Town rankings"
    if vp == "mobile":
        assert "Town rankings" in page.locator("#menu-button").inner_text()
        page.locator("#menu-button").click()
        assert page.locator("#main-nav").is_visible()
        page.keyboard.press("Escape")
        assert not page.locator("#main-nav").is_visible()
    assert_clean(page, vp)
