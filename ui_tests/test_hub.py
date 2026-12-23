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


def _status(down: tuple[str, ...] = ()) -> dict:
    sites = {
        site["id"]: {"state": "up", "code": 200, "ms": 80, "data_age_s": 120, "data_note": "fresh"}
        for site in LIVE
    }
    for site_id in down:
        sites[site_id] = {"state": "down", "code": 503, "ms": None, "error": "HTTPError"}
    return {"checked": "2026-12-23T20:45:00+02:00", "sites": sites}


def _status_with(overrides: dict[str, dict]) -> dict:
    status = _status()
    status["sites"].update(overrides)
    return status


DOWN = {"state": "down", "code": 503, "ms": None, "error": "HTTPError"}
STALE = {"state": "stale", "code": 200, "ms": 80, "data_age_s": 900_000, "data_note": "old"}
STALE_SOURCE = {
    "state": "stale",
    "code": 200,
    "ms": 80,
    "data_age_s": 450_000,
    "data_note": "oldest of 67 live chain feeds",
    "data_scope": "oldest_feed",
}
LATE = {
    "state": "degraded",
    "code": 200,
    "ms": 80,
    "data_age_s": 100,
    "data_label": "feed running late",
    "data_note": "late",
}
DEGRADED = {
    "state": "degraded",
    "code": 200,
    "ms": 80,
    "data_age_s": 100,
    "data_label": "health check failed",
    "data_note": "health check did not answer",
}


def _advance_clock_until(page, condition, attempts=200):
    for _ in range(attempts):
        page.clock.run_for(50)
        if condition():
            return True
    return condition()


PHONE_VIEWPORTS = [
    {"width": 320, "height": 568},
    {"width": 375, "height": 667},
    {"width": 390, "height": 844},
]


@pytest.mark.parametrize("viewport", PHONE_VIEWPORTS)
def test_first_open_stays_near_the_fold_on_short_phones(page, base, viewport):
    page.set_viewport_size(viewport)
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(_status())
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Updated/.test(document.querySelector('#site-buses .state')?.textContent || '')",
        timeout=30_000,
    )
    # The bilingual intro, live status and topic guidance stay visible; the first Open
    # action just has to fit near the fold instead of being pushed far below it.
    assert page.locator(".lead").is_visible()
    assert page.locator("#chip-up").is_visible()
    assert page.locator(".topic .pick").first.is_visible()
    opened = page.locator("#site-buses a.btn.main").bounding_box()
    assert opened is not None
    assert opened["y"] + opened["height"] <= viewport["height"] - 16
    header = page.locator("header").bounding_box()
    assert header is not None and header["height"] <= 220
    assert_clean(page, "mobile")


ALL_DOWN = {site["id"]: DOWN for site in LIVE}
SIX_DOWN = {site["id"]: DOWN for site in LIVE[:6]}


@pytest.mark.parametrize("viewport", PHONE_VIEWPORTS)
@pytest.mark.parametrize(
    "issues,attention",
    [
        ({}, None),
        (
            {
                "supermarkets": DOWN,
                "flights": STALE,
                "buses": STALE_SOURCE,
                "busmap": LATE,
                "nadlan2": DEGRADED,
            },
            5,
        ),
        (SIX_DOWN, 6),
        (ALL_DOWN, len(LIVE)),
    ],
    ids=["all-up", "mixed", "six-down", "all-down"],
)
def test_phone_summary_collapses_many_sites_and_keeps_first_open_above_fold(
    page, base, viewport, issues, attention
):
    page.set_viewport_size(viewport)
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with(issues)),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function("() => !document.querySelector('#chip-up .spin')", timeout=30_000)
    compact = page.locator("#chip-up .compact")
    if attention is None:
        assert compact.count() == 0 or compact.is_hidden()
        assert "All 9 sites are up to date" in page.locator("#chip-up").inner_text()
    else:
        assert compact.is_visible()
        text = compact.inner_text()
        assert f"{attention} sites need attention" in text
        assert "אתרים דורשים תשומת לב" in text
        assert compact.locator('[lang="he"][dir="rtl"]').count() == 1
        assert page.locator("#chip-up .problem:visible").count() == 0
    measured = page.evaluate(
        """() => {
          const chip = document.querySelector('#chip-up');
          const compact = chip.querySelector('.compact');
          const c = compact ? compact.getBoundingClientRect() : null;
          const line = compact ? (() => {
            const r = document.createRange();
            r.selectNodeContents(compact.querySelector('.bi-en'));
            return r.getClientRects()[0];
          })() : null;
          const d = chip.querySelector('.dot').getBoundingClientRect();
          const open = document.querySelector('#site-buses a.btn.main').getBoundingClientRect();
          return {chip: chip.getBoundingClientRect().height, dot: d.top + d.height / 2,
                  line: line ? line.top + line.height / 2 : null,
                  openBottom: open.bottom,
                  header: document.querySelector('header').getBoundingClientRect().height};
        }"""
    )
    assert measured["chip"] <= 60, f"summary is not one line: {measured}"
    if attention is not None:
        assert abs(measured["dot"] - measured["line"]) <= 3, measured
    assert measured["openBottom"] <= viewport["height"] - 16
    assert_clean(page, "mobile")


@pytest.mark.parametrize("viewport", PHONE_VIEWPORTS)
def test_short_phone_single_issue_keeps_44px_links_and_first_line_dot(page, base, viewport):
    page.set_viewport_size(viewport)
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with({"buses": STALE_SOURCE})),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /price source/.test(document.querySelector('#site-buses .state')?.textContent || '')",
        timeout=30_000,
    )
    assert page.locator("#chip-up .compact").is_hidden()
    link = page.locator("#chip-up a").first
    box = link.bounding_box()
    assert box is not None and box["height"] >= 44, box
    measured = page.evaluate(
        """() => {
          const center = r => r.top + r.height / 2;
          const chip = document.querySelector('#chip-up');
          const dot = chip.querySelector('.dot').getBoundingClientRect();
          const firstRange = document.createRange();
          firstRange.selectNodeContents(chip.querySelector('.problem-head .bi-en'));
          const first = firstRange.getClientRects()[0];
          const status = document.querySelector('#site-buses .status');
          const statusDot = status.querySelector('.dot').getBoundingClientRect();
          const range = document.createRange();
          range.selectNodeContents(status.querySelector('.state .bi-en'));
          const line = range.getClientRects()[0];
          return {chipDot: center(dot), firstLine: center(first),
                  statusDot: center(statusDot), statusLine: center(line)};
        }"""
    )
    assert abs(measured["chipDot"] - measured["firstLine"]) <= 2, measured
    assert abs(measured["statusDot"] - measured["statusLine"]) <= 2, measured
    assert "older feed" not in page.locator("#chip-up").inner_text()
    assert "oldest price source" not in page.locator("#chip-up").inner_text().lower()
    assert "Oldest price source updated" in page.locator("#site-buses .state").inner_text()
    assert_clean(page, "mobile")


def test_down_card_placeholder_does_not_repeat_the_description(page, base):
    page.set_viewport_size({"width": 375, "height": 667})
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with({"supermarkets": DOWN})),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Not responding/.test(document.querySelector('#site-supermarkets .state')?.textContent || '')",
        timeout=30_000,
    )
    card = page.locator("#site-supermarkets")
    desc = card.locator(".site-d").inner_text()
    placeholder_el = card.locator(".placeholder .ph-text")
    placeholder = placeholder_el.inner_text()
    assert "Preview is unavailable while the site is not responding." in placeholder
    assert "התצוגה המקדימה אינה זמינה בזמן שהאתר אינו מגיב." in placeholder
    assert placeholder_el.locator('[lang="he"][dir="rtl"]').count() == 1
    assert desc not in placeholder
    assert_clean(page, "mobile")


def test_status_detail_is_an_accessible_description_not_hover_title(page, base):
    page.set_viewport_size({"width": 390, "height": 844})
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with({"supermarkets": DOWN})),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Not responding/.test(document.querySelector('#site-supermarkets .state')?.textContent || '')",
        timeout=30_000,
    )
    status = page.locator("#site-supermarkets .status")
    assert status.get_attribute("title") is None
    described_by = status.get_attribute("aria-describedby")
    assert described_by
    desc = page.locator("#" + described_by)
    assert "HTTP 503" in (desc.text_content() or "")
    assert desc.locator('[lang="he"][dir="rtl"]').count() == 1
    state = page.locator("#site-supermarkets .state")
    assert "Not responding" in state.inner_text()
    assert "לא מגיב" in state.inner_text()
    assert state.locator('[lang="he"][dir="rtl"]').count() == 1


def test_hub_open_label_is_label_in_name_compatible_with_marked_visible_hebrew(page, base):
    page.set_viewport_size({"width": 390, "height": 844})
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with({"supermarkets": DOWN, "flights": STALE})),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.querySelector('#chip-up')?.classList.contains('many')", timeout=30_000
    )
    link = page.locator("#site-buses a.btn.main")
    label = link.get_attribute("aria-label") or ""
    assert label == "Open פתחו Stride Explorer in a new tab"
    assert "Open" in label and "פתחו" in label
    assert link.locator('span[lang="en"][dir="ltr"]').inner_text().strip() == "Open"
    assert link.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "פתחו"
    preview = page.locator("#site-buses .peek")
    preview_label = preview.get_attribute("aria-label") or ""
    assert preview_label == "Preview תצוגה of Stride Explorer"
    assert preview.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "תצוגה"
    refresh_label = page.locator("#refresh").get_attribute("aria-label") or ""
    assert "Recheck status" in refresh_label and "בדקו את כל האתרים" in refresh_label
    footer_link = page.locator("footer a")
    footer_label = footer_link.get_attribute("aria-label") or ""
    assert "Source code" in footer_label and "קוד המקור" in footer_label
    assert footer_link.locator('span[lang="en"][dir="ltr"]').inner_text().strip() == "Source code"
    assert footer_link.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "קוד המקור"
    chip_he = page.locator('#chip-up .compact [lang="he"][dir="rtl"]')
    assert chip_he.count() == 1 and "אתרים" in chip_he.inner_text()
    assert page.locator('footer p[lang="he"][dir="rtl"]').is_visible()
    assert "כל פרויקט מפרסם" in page.locator('footer p[lang="he"]').inner_text()
    assert_clean(page, "mobile")


def test_failed_status_then_ok_announces_recovery_in_the_live_region(page, base):
    calls: list[int] = []

    def status_route(route):
        calls.append(1)
        if len(calls) == 2:
            route.fulfill(status=503, content_type="application/json", body="{}")
        else:
            route.fulfill(status=200, content_type="application/json", body=json.dumps(_status()))

    page.route("**/api/status*", status_route)
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.querySelector('#chip-up').textContent.includes('All 9 sites are up to date')",
        timeout=30_000,
    )
    page.click("#refresh")
    page.wait_for_function("() => !document.querySelector('#warn').hidden", timeout=30_000)
    warn = page.locator("#warn")
    assert "We can't check the sites right now" in warn.inner_text()
    assert "לא מצליחים לבדוק את האתרים כרגע" in warn.inner_text()
    assert warn.locator('[lang="he"][dir="rtl"]').count() == 1

    page.click("#refresh")
    page.wait_for_function(
        "() => document.querySelector('#status-live').textContent.includes('Site status is back.')",
        timeout=30_000,
    )
    live = page.locator("#status-live")
    assert live.get_attribute("role") == "status"
    assert "Site status is back." in live.inner_text()
    assert "מצב האתרים חזר." in live.inner_text()
    assert "All 9 sites are up to date" in live.inner_text()
    assert page.locator("#warn").is_hidden()


def test_preview_toggle_opens_focuses_closes_and_restores_focus(page, base):
    page.set_viewport_size({"width": 390, "height": 844})
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(_status())
        ),
    )
    page.route(
        "https://bus.ziondata.link/**",
        lambda route: route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><title>preview</title><button id='inside'>inside</button>",
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Updated/.test(document.querySelector('#site-buses .state')?.textContent || '')",
        timeout=30_000,
    )
    placeholder = page.locator("#site-buses .placeholder")
    placeholder_before = placeholder.is_hidden()
    before = page.evaluate(
        """() => [...document.querySelectorAll('#site-buses a.btn.main, #site-buses button.peek')]
          .filter(e => !e.hidden).map(e => e.tagName + ':' + (e.getAttribute('aria-label') || e.innerText.trim()))"""
    )
    assert len(before) == 2
    assert before[0] == "A:Open פתחו Stride Explorer in a new tab"
    assert before[1] == "BUTTON:Preview תצוגה of Stride Explorer"
    preview = page.locator("#site-buses .peek")
    assert preview.get_attribute("aria-expanded") == "false"
    preview.focus()
    page.keyboard.press("Enter")
    page.wait_for_function(
        "() => document.querySelector('#site-buses iframe.live-frame') && document.activeElement?.tagName === 'IFRAME'",
        timeout=30_000,
    )
    assert page.evaluate("document.activeElement.id") == "preview-buses"
    assert preview.is_visible()
    assert preview.get_attribute("aria-expanded") == "true"
    assert preview.get_attribute("aria-label") == "Close preview סגרו תצוגה of Stride Explorer"
    assert preview.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "סגרו תצוגה"
    assert page.locator("#site-buses .placeholder").is_hidden()
    order = page.evaluate(
        """() => [...document.querySelector('#site-buses').children].map(e => e.className || e.tagName)"""
    )
    assert order[:3] == ["card-top", "placeholder", "live-frame"]
    after = page.evaluate(
        """() => [...document.querySelectorAll('#site-buses a.btn.main, #site-buses button.peek, #site-buses iframe.live-frame')]
          .filter(e => e.tagName === 'IFRAME' || !e.hidden).map(e => e.tagName)"""
    )
    assert after == ["A", "BUTTON", "IFRAME"]

    preview.click()
    page.wait_for_function(
        "() => !document.querySelector('#site-buses iframe.live-frame')", timeout=30_000
    )
    assert page.evaluate("document.activeElement.classList.contains('peek')")
    assert preview.get_attribute("aria-expanded") == "false"
    assert preview.get_attribute("aria-label") == "Preview תצוגה of Stride Explorer"
    assert preview.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "תצוגה"
    assert placeholder.count() == 1 and placeholder.is_hidden() is placeholder_before
    live = page.locator("#status-live")
    page.wait_for_function(
        "() => document.querySelector('#status-live').textContent.includes('Preview closed for Stride Explorer.')",
        timeout=30_000,
    )
    assert "Preview closed for Stride Explorer." in live.inner_text()
    assert "התצוגה המקדימה של Stride Explorer נסגרה." in live.inner_text()


def test_mixed_status_desktop_keeps_healthy_card_compact(page, base):
    page.set_viewport_size({"width": 1280, "height": 800})
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status(("supermarkets",))),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Not responding/.test(document.querySelector('#site-supermarkets .state')?.textContent || '')",
        timeout=30_000,
    )
    measured = page.evaluate(
        """() => {
          const box = id => {
            const card = document.getElementById(id).getBoundingClientRect();
            const open = document.querySelector('#' + id + ' a.btn.main').getBoundingClientRect();
            return {height: card.height, openBottom: open.bottom - card.top, blank: card.bottom - open.bottom};
          };
          return {down: box('site-supermarkets'), healthy: box('site-supermarket2')};
        }"""
    )
    assert measured["healthy"]["height"] < measured["down"]["height"]
    assert measured["healthy"]["blank"] <= 24


def test_recheck_keeps_focus_and_politely_announces_status(page, base):
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body=json.dumps(_status())
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.querySelector('#chip-up').textContent.includes('All 9 sites are up to date')",
        timeout=30_000,
    )
    page.focus("#refresh")
    page.keyboard.press("Enter")
    page.wait_for_function(
        "() => document.querySelector('#status-live').textContent.includes('Status refreshed.')",
        timeout=30_000,
    )
    assert page.evaluate("document.activeElement.id") == "refresh"
    assert page.locator("#refresh").is_disabled() is False
    refresh_text = page.locator("#refresh").inner_text()
    assert "Recheck status" in refresh_text and "בדקו את כל האתרים" in refresh_text
    refresh_name = page.locator("#refresh").get_attribute("aria-label") or ""
    assert "Recheck status of all sites" in refresh_name
    assert "בדקו את כל האתרים" in refresh_name
    assert page.get_by_role("button", name=re.compile("Recheck status of all sites")).count() == 1
    live = page.locator("#status-live")
    assert live.get_attribute("role") == "status"
    assert live.get_attribute("aria-live") == "polite"
    assert "All 9 sites are up to date" in live.inner_text()


def test_background_poll_does_not_steal_focus(page, base):
    page.clock.install()
    calls: list[int] = []

    def status_route(route):
        calls.append(1)
        route.fulfill(status=200, content_type="application/json", body=json.dumps(_status()))

    page.route("**/api/status*", status_route)
    page.goto(base + "/", wait_until="domcontentloaded")
    page.clock.run_for(500)
    assert _advance_clock_until(page, lambda: bool(calls)), "initial status request did not run"
    page.focus("#refresh")
    page.clock.fast_forward(30_100)
    assert _advance_clock_until(page, lambda: len(calls) >= 2), "background poll did not run"
    assert page.evaluate("document.activeElement.id") == "refresh"


def test_background_poll_keeps_focus_on_status_link(page, base):
    page.clock.install()
    calls: list[int] = []

    def status_route(route):
        calls.append(1)
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status(("supermarkets",))),
        )

    page.route("**/api/status*", status_route)
    page.goto(base + "/", wait_until="domcontentloaded")
    page.clock.run_for(500)
    assert _advance_clock_until(page, lambda: bool(calls)), "initial status request did not run"
    assert _advance_clock_until(
        page, lambda: page.evaluate("Boolean(document.querySelector('#chip-up a'))")
    )
    assert page.locator("#chip-up a").count() == 1
    page.focus("#chip-up a")
    page.clock.fast_forward(30_100)
    assert _advance_clock_until(page, lambda: len(calls) >= 2), "background poll did not run"
    assert page.evaluate("document.activeElement.getAttribute('href')") == "#site-supermarkets"


def test_background_poll_does_not_steal_focus_from_an_open_preview(page, base):
    page.clock.install()
    page.set_viewport_size({"width": 390, "height": 844})
    calls: list[int] = []

    def status_route(route):
        calls.append(1)
        route.fulfill(status=200, content_type="application/json", body=json.dumps(_status()))

    page.route("**/api/status*", status_route)
    page.route(
        "https://bus.ziondata.link/**",
        lambda route: route.fulfill(
            status=200,
            content_type="text/html",
            body="<!doctype html><title>preview</title><button id='inside'>inside</button>",
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.clock.run_for(500)
    assert _advance_clock_until(page, lambda: bool(calls)), "initial status request did not run"
    assert _advance_clock_until(
        page, lambda: page.evaluate("Boolean(document.querySelector('#site-buses .peek'))")
    )
    page.focus("#site-buses .peek")
    page.keyboard.press("Enter")
    page.wait_for_function(
        "() => document.querySelector('#site-buses iframe.live-frame') && document.activeElement?.tagName === 'IFRAME'",
        timeout=30_000,
    )
    page.clock.fast_forward(30_100)
    assert _advance_clock_until(page, lambda: len(calls) >= 2), "background poll did not run"
    assert page.evaluate("document.activeElement.id") == "preview-buses"
    assert page.locator("#site-buses iframe.live-frame").count() == 1
    assert page.locator("#site-buses .peek").get_attribute("aria-expanded") == "true"


def test_mobile_compact_summary_announces_site_and_problem_even_when_hidden(page, base):
    page.clock.install()
    page.set_viewport_size({"width": 390, "height": 844})
    first = _status_with(
        {
            "supermarkets": DOWN,
            "flights": STALE,
            "buses": STALE_SOURCE,
            "busmap": LATE,
            "nadlan2": DEGRADED,
        }
    )
    second = _status_with(
        {
            "buses": DOWN,
            "flights": STALE,
            "supermarkets": STALE_SOURCE,
            "busmap": LATE,
            "nadlan2": DEGRADED,
        }
    )
    calls: list[int] = []

    def status_route(route):
        calls.append(1)
        body = first if len(calls) == 1 else second
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/api/status*", status_route)
    page.goto(base + "/", wait_until="domcontentloaded")
    page.clock.run_for(500)
    assert _advance_clock_until(page, lambda: bool(calls)), "initial status request did not run"
    assert _advance_clock_until(
        page,
        lambda: page.evaluate("document.querySelector('#chip-up')?.classList.contains('many')"),
    )
    assert page.locator("#chip-up .compact").is_visible()
    assert page.locator("#chip-up .problem:visible").count() == 0
    before = page.locator("#chip-up").inner_text()
    assert "5 sites need attention" in before
    assert "Supermarket Explorer" not in before

    page.clock.fast_forward(30_100)
    assert _advance_clock_until(page, lambda: len(calls) >= 2), "background poll did not run"
    assert page.wait_for_function(
        "() => document.querySelector('#status-live').textContent.includes('Stride Explorer')",
        timeout=30_000,
    )
    live = page.locator("#status-live")
    text = live.inner_text()
    # The visual compact summary is identical ("5 sites need attention"), yet the
    # affected site changed; the structured announcement must still describe both.
    assert "Site status updated." in text
    assert "1 site is down" in text and "Stride Explorer" in text
    assert "1 site has an older price source" in text and "Supermarket Explorer" in text
    assert "אתר לא מגיב" in text and "אתר עם מקור מחירים ישן" in text
    assert live.locator('[lang="en"][dir="ltr"]').count() == 1
    assert live.locator('[lang="he"][dir="rtl"]').count() == 1
    assert "All 9 sites are up to date" not in text


def test_missing_price_freshness_is_not_counted_as_up_to_date(page, base):
    page.set_viewport_size({"width": 390, "height": 844})
    unknown = {
        "state": "unknown",
        "code": 200,
        "ms": 80,
        "data_age_s": None,
        "data_note": "freshness not published",
        "data_unknown": True,
    }
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with({"supermarkets": unknown})),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => /Data freshness unknown/.test(document.querySelector('#site-supermarkets .state')?.textContent || '')",
        timeout=30_000,
    )
    chip = page.locator("#chip-up")
    assert "All 9 sites are up to date" not in chip.inner_text()
    assert "1 site has unknown data freshness" in chip.inner_text()
    assert "Supermarket Explorer" in chip.inner_text()
    state = page.locator("#site-supermarkets .state")
    assert "Data freshness unknown" in state.inner_text()
    assert "עדכניות הנתונים לא ידועה" in state.inner_text()
    page.click("#refresh")
    page.wait_for_function(
        "() => document.querySelector('#status-live').textContent.includes('unknown data freshness')",
        timeout=30_000,
    )
    live = page.locator("#status-live").inner_text()
    assert "1 site has unknown data freshness: Supermarket Explorer" in live
    assert "All 9 sites are up to date" not in live
    assert_clean(page, "mobile")


SINGLE_ISSUES = [
    ("stale-source", {"buses": STALE_SOURCE}, "Oldest price source updated"),
    ("stale", {"buses": STALE}, "Not updated for"),
    ("down", {"buses": DOWN}, "Not responding"),
    ("degraded-late", {"buses": LATE}, "Live data is running late"),
    ("degraded-health", {"buses": DEGRADED}, "Not answering properly"),
]


@pytest.mark.parametrize("viewport", PHONE_VIEWPORTS)
@pytest.mark.parametrize(
    "issues,expected",
    [(issues, expected) for _, issues, expected in SINGLE_ISSUES],
    ids=[name for name, _, _ in SINGLE_ISSUES],
)
def test_each_single_issue_keeps_first_open_above_fold(page, base, viewport, issues, expected):
    page.set_viewport_size(viewport)
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with(issues)),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function("() => !document.querySelector('#chip-up .spin')", timeout=30_000)
    state = page.locator("#site-buses .state").inner_text()
    assert expected in state
    assert page.locator(".lead").is_visible()
    assert page.locator("#chip-up").is_visible()
    assert page.locator(".topic .pick").first.is_visible()
    opened = page.locator("#site-buses a.btn.main").bounding_box()
    assert opened is not None
    assert opened["y"] + opened["height"] <= viewport["height"] - 16
    assert_clean(page, "mobile")


def test_bilingual_rows_are_stacked_and_controls_keep_44px_targets(page, base):
    page.set_viewport_size({"width": 390, "height": 844})
    issues = {
        "supermarkets": DOWN,
        "flights": STALE,
        "buses": STALE_SOURCE,
        "busmap": LATE,
        "nadlan2": DEGRADED,
    }
    page.route(
        "**/api/status*",
        lambda route: route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(_status_with(issues)),
        ),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.querySelector('#chip-up')?.classList.contains('many')",
        timeout=30_000,
    )
    measured = page.evaluate(
        """() => {
          const box = sel => {
            const e = document.querySelector(sel);
            const r = e.getBoundingClientRect();
            return {height: r.height, text: e.innerText};
          };
          const stacked = sel => {
            const bi = document.querySelector(sel + ' .bi');
            const en = bi.querySelector('.bi-en').getBoundingClientRect();
            const he = bi.querySelector('.bi-he').getBoundingClientRect();
            return {display: getComputedStyle(bi).display, enBottom: en.bottom, heTop: he.top};
          };
          return {
            refresh: box('#refresh'),
            open: box('#site-buses a.btn.main'),
            preview: box('#site-buses .peek'),
            footer: box('footer a'),
            compact: stacked('#chip-up .compact'),
            status: stacked('#site-buses .status'),
            footerStack: stacked('footer a'),
            openStack: stacked('#site-buses a.btn.main'),
            separators: document.querySelectorAll('.bi-sep').length,
          };
        }"""
    )
    for name in ("refresh", "open", "preview", "footer"):
        assert measured[name]["height"] >= 44, (name, measured[name])
        assert "\n" in measured[name]["text"], (name, measured[name]["text"])
    for name in ("compact", "status", "footerStack", "openStack"):
        assert measured[name]["display"] == "grid", (name, measured[name])
        assert measured[name]["enBottom"] <= measured[name]["heTop"], (name, measured[name])
    assert measured["separators"] == 0


def test_list_failure_retry_button_is_bilingual_stacked_and_44px(page, base):
    page.route(
        "**/sites.json*",
        lambda route: route.fulfill(status=503, content_type="text/plain", body="no"),
    )
    page.goto(base + "/", wait_until="domcontentloaded")
    retry = page.locator("#retry")
    retry.wait_for(timeout=30_000)
    assert retry.get_attribute("aria-label") == "Try again נסו שוב"
    assert retry.locator('span[lang="en"][dir="ltr"]').inner_text().strip() == "Try again"
    assert retry.locator('span.he[lang="he"][dir="rtl"]').inner_text().strip() == "נסו שוב"
    box = retry.bounding_box()
    assert box is not None and box["height"] >= 44
    measured = page.evaluate(
        """() => {
          const bi = document.querySelector('#retry .bi');
          const en = bi.querySelector('.bi-en').getBoundingClientRect();
          const he = bi.querySelector('.bi-he').getBoundingClientRect();
          return {display: getComputedStyle(bi).display, enBottom: en.bottom, heTop: he.top};
        }"""
    )
    assert measured["display"] == "grid"
    assert measured["enBottom"] <= measured["heTop"]
