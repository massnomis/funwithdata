"""Nadlan 2 (median price per m2), NADLAN2_URL, default port 8780. Skipped when nothing listens there."""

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
