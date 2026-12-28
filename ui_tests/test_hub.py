"""ziondata.link front page (hub), HUB_URL, default port 8790."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from ui_helpers import assert_clean, assert_link_preview, assert_links_answer, require_up, site_url

SITES = json.loads(
    (Path(__file__).resolve().parent.parent / "apps" / "hub" / "sites.json").read_text()
)["sites"]
LIVE = [s for s in SITES if not s.get("planned")]


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("HUB_URL"), "hub")


def test_every_site_card_shows(page, vp, base):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle", timeout=60_000)
    assert_clean(page, vp)
    for site in SITES:
        card = page.locator(f"#site-{site['id']}")
        assert card.count() == 1, f"card missing for {site['name']}"
        assert page.locator(f"#site-{site['id']} h3", has_text=site["name"]).count() == 1


@pytest.mark.parametrize("site", LIVE, ids=lambda s: s["id"])
def test_open_link_goes_to_right_host(page, vp, base, site):
    page.goto(base + "/", wait_until="domcontentloaded")
    link = page.locator(f"#site-{site['id']} a.btn.main")
    assert link.count() == 1, f"no Open link for {site['name']}"
    href = link.get_attribute("href")
    assert urlsplit(href).hostname == urlsplit(site["url"]).hostname, f"{href} != {site['url']}"
    assert urlsplit(href).scheme == "https"


def test_status_loads(page, vp, base):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => !/checking/i.test(document.getElementById('chip-up').textContent)", timeout=60_000
    )
    text = page.locator("#chip-up").inner_text()
    assert not re.search(r"unavailable|unknown", text, re.I), f"status did not load: {text}"
    assert page.locator("#warn").is_hidden(), (
        "status warning shown: " + page.locator("#warn").inner_text()
    )
    assert_clean(page, vp)


def test_jump_links_and_preview(page, vp, base):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle", timeout=60_000)
    assert_links_answer(page, base)
    assert_link_preview(page)


def test_category_menu_and_badges(page, vp, base):
    """Categories jump to their section; each pair says where to start."""
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_load_state("networkidle", timeout=60_000)
    for cat in ["Buses", "Flights", "Groceries", "Property", "Places", "About & data"]:
        assert page.locator("#jump a", has_text=cat).count() == 1, f"no category link {cat}"
    assert page.locator("#site-busmap .role.start").inner_text() == "Start here"
    assert page.locator("#site-buses .role.deeper").inner_text() == "Deeper explorer"
    page.locator("#jump a", has_text="Groceries").click()
    page.wait_for_timeout(600)
    assert page.evaluate("() => location.hash") == "#topic-groceries"
    assert_clean(page, vp)
