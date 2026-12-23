"""Stride Explorer (buses), BUS_URL, default port 8720."""

from __future__ import annotations

import os
import re

import pytest
from ui_helpers import (
    assert_clean,
    assert_link_preview,
    assert_links_answer,
    click_button,
    click_tab,
    open_app,
    require_up,
    site_url,
    type_into,
    wait_streamlit,
)

PAGES = ["home", "lines", "transfer", "planner", "corridors", "stations", "delays"]


@pytest.fixture(scope="module")
def base():
    return require_up(site_url("BUS_URL"), "buses")


@pytest.mark.parametrize("path", PAGES)
def test_every_page_renders(page, vp, base, path):
    open_app(page, f"{base}/{path}")
    assert_clean(page, vp)
    # The menu can arrive just after the first run ends, so wait for it.
    page.get_by_role("link", name=re.compile("Lines")).first.wait_for(state="attached")


def test_home_links_and_preview(page, vp, base):
    open_app(page, base + "/")
    assert_clean(page, vp)
    assert_links_answer(page, base)
    page.goto(base + "/", wait_until="domcontentloaded")
    assert_link_preview(page)


def test_lines_pick_a_line(page, vp, base):
    open_app(page, f"{base}/lines")
    type_into(page, "Line number", "480")
    assert_clean(page, vp)
    page.get_by_text("Which way?").first.wait_for(timeout=30_000)  # shown once a line is picked


def test_transfer_two_lines(page, vp, base):
    open_app(page, f"{base}/transfer")
    type_into(page, "Line number (first)", "480")
    type_into(page, "Line number (then)", "1")
    wait_streamlit(page)
    assert_clean(page, vp)


def test_planner_sample_trip(page, vp, base):
    open_app(page, f"{base}/planner")
    click_button(page, "Try a sample trip")
    assert_clean(page, vp)
    click_tab(page, "Live traffic ETA")
    assert_clean(page, vp)


def test_corridors_and_stations_show(page, vp, base):
    open_app(page, f"{base}/corridors")
    click_button(page, "Show")
    assert_clean(page, vp)
    open_app(page, f"{base}/stations")
    assert_clean(page, vp)


def test_unusual_delays_scan(page, vp, base):
    open_app(page, f"{base}/delays")
    click_button(page, "Scan")
    assert_clean(page, vp)


@pytest.mark.skipif(
    os.environ.get("BUS_ADMIN") != "1",
    reason="API explorer is only in the admin build (STRIDE_ADMIN=1); set BUS_ADMIN=1 to run it",
)
def test_api_explorer_query(page, vp, base):
    open_app(page, f"{base}/api")
    assert_clean(page, vp)
    type_into(page, "Follow a line", "480", submit=True)
    assert_clean(page, vp)
