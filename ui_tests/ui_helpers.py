"""Shared helpers for the browser tests: waiting for Streamlit, error checks, controls."""

from __future__ import annotations

import contextlib
import os
import re
import urllib.error
import urllib.request

import pytest

DESKTOP = {"width": 1280, "height": 800}
MOBILE = {"width": 390, "height": 844}
VIEWPORTS = {"desktop": DESKTOP, "mobile": MOBILE}

DEFAULTS = {
    "BUS_URL": 8720,
    "SUPERMARKETS_URL": 8730,
    "ALIYAH_URL": 8740,
    "PLANES_URL": 8750,
    "NADLAN_URL": 8760,
    "FLIGHTS_URL": 8770,
    "NADLAN2_URL": 8785,
    "HUB_URL": 8790,
}


def site_url(env_name: str) -> str:
    """Base URL from the environment, defaulting to 127.0.0.1 on the port in HANDOFF.md."""
    return os.environ.get(env_name, f"http://127.0.0.1:{DEFAULTS[env_name]}").rstrip("/")


def require_up(base: str, name: str, timeout: float = 10) -> str:
    """Fail (not skip) when a live site is down, so a dead server is never a silent pass."""
    try:
        urllib.request.urlopen(base + "/", timeout=timeout).read(2048)
    except (urllib.error.URLError, OSError) as exc:  # noqa: PERF203
        pytest.fail(f"{name} is not answering at {base}/: {exc}")
    return base


def is_up(base: str, timeout: float = 5) -> bool:
    try:
        urllib.request.urlopen(base + "/", timeout=timeout).read(2048)
        return True
    except (urllib.error.URLError, OSError):
        return False


# ---- waiting ---------------------------------------------------------------------------------

_STREAMLIT_BUSY = """() => !document.querySelector(
    '[data-testid="stStatusWidget"], [data-testid="stSpinner"], [data-testid="stSkeleton"]')"""


def wait_streamlit(page, timeout: int = 90_000) -> None:
    """Wait for the Streamlit app to mount and for its run (and spinners) to finish."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout)
    page.wait_for_function(_STREAMLIT_BUSY, timeout=timeout, polling=250)
    # Placeholders and lazy images finish loading; live sockets do not count as network.
    with contextlib.suppress(Exception):
        page.wait_for_load_state("networkidle", timeout=15_000)
    page.wait_for_function(_STREAMLIT_BUSY, timeout=timeout, polling=250)
    page.wait_for_timeout(400)


def open_app(page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    wait_streamlit(page)


def open_static(page, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_load_state("networkidle", timeout=60_000)


# ---- error and layout checks -----------------------------------------------------------------

_PROBLEMS_JS = """() => {
  const out = [];
  const visible = e => e.offsetParent !== null || e.getClientRects().length > 0;
  for (const e of document.querySelectorAll(
      '[data-testid="stException"], [data-testid="stAlertContentError"], [data-testid="stExceptionGeneric"]')) {
    if (visible(e)) out.push('error box: ' + e.innerText.trim().slice(0, 160));
  }
  const text = (document.body && document.body.innerText) || '';
  if (/Traceback \\(most recent call last\\)/.test(text)) out.push('traceback text on page');
  if (/Error running app|Internal Server Error|Something went wrong/i.test(text))
    out.push('error text on page: ' + (text.match(/.{0,60}(Error running app|Internal Server Error|Something went wrong).{0,60}/i) || [''])[0]);
  if (text.trim().length < 15) out.push('blank page');
  return out;
}"""

_OVERFLOW_JS = """() => {
  const de = document.documentElement;
  return de.scrollWidth - de.clientWidth;
}"""


def collect_problems(page) -> list[str]:
    problems = list(page.evaluate(_PROBLEMS_JS))
    problems += [f"uncaught JS error: {e}" for e in getattr(page, "ui_js_errors", [])]
    return problems


def assert_clean(page, vp: str) -> None:
    """No error box, traceback, blank page or uncaught JS error. Phone: nothing scrolls sideways."""
    problems = collect_problems(page)
    if vp == "mobile":
        overflow = page.evaluate(_OVERFLOW_JS)
        if overflow > 2:
            problems.append(f"sideways scroll on phone width: {overflow}px wider than the screen")
    assert not problems, " | ".join(problems)


def assert_links_answer(page, base: str, limit: int = 40) -> None:
    """Same-site links and in-page anchors must not 404; external links are not fetched."""
    hrefs = page.evaluate(
        """() => [...document.querySelectorAll('a[href]')].map(a => a.getAttribute('href'))"""
    )
    seen, bad = set(), []
    anchors = [h for h in hrefs if h and h.startswith("#") and len(h) > 1]
    for h in anchors:
        exists = page.evaluate("(id) => !!document.getElementById(id.slice(1))", h)
        if not exists and h[1:] not in ("main",):
            bad.append(f"in-page link {h} has no target")
    site_links = []
    for h in hrefs:
        if not h or h.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        full = h if h.startswith("http") else base + (h if h.startswith("/") else "/" + h)
        if full.startswith(base) and full not in seen:
            seen.add(full)
            site_links.append(full)
    for full in site_links[:limit]:
        try:
            status = page.request.get(full, timeout=20_000, max_redirects=5).status
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{full} did not answer: {exc}")
            continue
        if status >= 400:
            bad.append(f"{full} answered {status}")
    assert not bad, " | ".join(bad[:10])


def assert_link_preview(page) -> None:
    """Sharing tags: og:title and og:description must have text."""
    found = page.evaluate(
        """() => ({
          title: (document.querySelector('meta[property="og:title"]') || {}).content || '',
          desc: (document.querySelector('meta[property="og:description"]') || {}).content || '',
        })"""
    )
    assert found["title"].strip(), "no og:title meta tag"
    assert found["desc"].strip(), "no og:description meta tag"


# ---- Streamlit controls ----------------------------------------------------------------------

_WIDGET_ANCESTOR = (
    "xpath=ancestor::*[@data-testid='stSelectbox' or @data-testid='stMultiSelect' "
    "or @data-testid='stTextInput' or @data-testid='stNumberInput' or @data-testid='stTextArea' "
    "or @data-testid='stRadio' or @data-testid='stToggle' or @data-testid='stCheckbox' "
    "or @data-testid='stSlider' or @data-testid='stDateInput'][1]"
)


def widget(page, label: str):
    """The Streamlit widget whose label is exactly the text, else whose label contains it."""
    exact = page.locator('[data-testid="stWidgetLabel"]').filter(
        has_text=re.compile(rf"^\s*{re.escape(label)}\s*$")
    )
    lab = (
        exact if exact.count() else page.locator('[data-testid="stWidgetLabel"]', has_text=label)
    ).first
    return lab.locator(_WIDGET_ANCESTOR)


def pick_option(page, label: str, text: str) -> None:
    """Open a selectbox by its label, type to filter, choose the matching option."""
    box = widget(page, label)
    box.first.locator("input").first.click()
    box.first.locator("input").first.fill(text)
    option = page.get_by_role("option", name=re.compile(re.escape(text), re.I)).first
    option.wait_for(timeout=15_000)
    option.click()
    wait_streamlit(page)


def type_into(page, label: str, text: str, submit: bool = True) -> None:
    box = widget(page, label).first.locator("input, textarea").first
    box.click()
    box.fill(text)
    if submit:
        box.press("Enter")
    wait_streamlit(page)


def toggle(page, label: str, on: bool | None = None) -> None:
    """Flip a Streamlit toggle or checkbox by its label."""
    el = (
        page.locator('[data-testid="stToggle"], [data-testid="stCheckbox"]')
        .filter(has_text=label)
        .first
    )
    el.wait_for(timeout=15_000)
    # JS click: toggles can sit outside the visible area (sidebar, wide rows) where a mouse click misses
    el.locator("label").first.evaluate("e => e.click()")
    wait_streamlit(page)


def click_tab(page, name: str) -> None:
    tab = page.get_by_role("tab", name=re.compile(re.escape(name), re.I)).first
    tab.click()
    wait_streamlit(page)


def click_button(page, name: str) -> None:
    btn = page.get_by_role("button", name=re.compile(re.escape(name), re.I)).first
    btn.wait_for(timeout=20_000)
    btn.click()
    wait_streamlit(page)


def tab_names(page) -> list[str]:
    return [t.strip() for t in page.get_by_role("tab").all_inner_texts() if t.strip()]


def screenshot_name(nodeid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", nodeid)[:180]


def multi_pick(page, label: str, text: str) -> None:
    """Add one option to a Streamlit multiselect by its label (type, then choose)."""
    box = widget(page, label).first
    box.locator("input").first.click()
    box.locator("input").first.fill(text)
    option = page.get_by_role("option", name=re.compile(re.escape(text), re.I)).first
    option.wait_for(timeout=20_000)
    option.click()
    page.keyboard.press("Escape")
    wait_streamlit(page)


def visible_tabs(page):
    """Tabs that are on screen now (Streamlit keeps hidden tab sets in the DOM)."""
    return page.locator('[role="tab"]:visible')


def multi_remove_first(page, label: str) -> None:
    """Remove the first selected chip of a Streamlit multiselect (chips carry 'Remove <name>')."""
    chip = widget(page, label).first.locator('button[aria-label^="Remove"]').first
    chip.wait_for(timeout=15_000)
    chip.evaluate("e => e.click()")
    wait_streamlit(page)


def click_slider_track(page, label_or_index=0, fraction: float = 0.3) -> None:
    """Move a Streamlit slider by clicking its track (its thumbs carry no ARIA role here)."""
    sl = (
        page.locator('[data-testid="stSlider"]').nth(label_or_index)
        if isinstance(label_or_index, int)
        else widget(page, label_or_index).first
    )
    sl.wait_for(timeout=15_000)
    sl.scroll_into_view_if_needed()
    box = sl.bounding_box()
    sl.click(position={"x": box["width"] * fraction, "y": box["height"] / 2})
    wait_streamlit(page)


def click_tab_index(page, index: int) -> None:
    visible_tabs(page).nth(index).click()
    wait_streamlit(page)


def visit_all_tabs(page, vp: str) -> list[str]:
    """Click every visible tab at the top level, checking each one. Returns the tab names."""
    visible_tabs(page).first.wait_for(timeout=60_000)
    names = []
    for i in range(visible_tabs(page).count()):
        names.append(visible_tabs(page).nth(i).inner_text().strip())
        click_tab_index(page, i)
        assert_clean(page, vp)
    return names


def tab_exact(page, name: str) -> None:
    page.get_by_role("tab", name=name, exact=True).first.click()
    wait_streamlit(page)


def pick_first_option(page, panel_selector: str = '[role="tabpanel"]:visible') -> None:
    """In the visible tab panel, open the first dropdown and choose its second entry."""
    box = page.locator(f'{panel_selector} [data-testid="stSelectbox"]:visible').first
    box.locator("input").first.click()
    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    wait_streamlit(page)


def open_sidebar_if_closed(page) -> None:
    """On a phone the Streamlit sidebar starts collapsed; open it so its controls can be used."""
    sb = page.locator('[data-testid="stSidebar"]').first
    if sb.count() and sb.is_visible():
        return
    btn = page.locator(
        '[data-testid="collapsedControl"], [data-testid="stExpandSidebarButton"], '
        'button[aria-label*="sidebar" i]'
    ).first
    if btn.count():
        btn.click()
        sb.wait_for(timeout=15_000)
        wait_streamlit(page)
