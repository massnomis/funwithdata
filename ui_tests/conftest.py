"""Browser tests for the ziondata sites. Each test runs at a desktop and a phone viewport.

Base URLs come from the environment (BUS_URL, SUPERMARKETS_URL, ALIYAH_URL, PLANES_URL,
NADLAN_URL, FLIGHTS_URL, NADLAN2_URL, HUB_URL); the default is 127.0.0.1 on the port in HANDOFF.md.
Chromium is read from .venv-ui/browsers inside this worktree. A failing test saves a screenshot
to ui_tests/artifacts/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(ROOT / ".venv-ui" / "browsers"))

from ui_helpers import VIEWPORTS, screenshot_name  # noqa: E402

ARTIFACTS = HERE / "artifacts"


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"rep_{rep.when}", rep)


@pytest.fixture(params=["desktop", "mobile"])
def vp(request):
    return request.param


@pytest.fixture
def page(browser, vp, request):
    """A fresh browser page at the viewport; records uncaught JS errors on the page."""
    context = browser.new_context(
        viewport=VIEWPORTS[vp], device_scale_factor=2, ignore_https_errors=True
    )
    context.set_default_timeout(20_000)
    pg = context.new_page()
    pg.ui_js_errors = []
    pg.on("pageerror", lambda exc: pg.ui_js_errors.append(str(exc)[:200]))
    yield pg
    rep = getattr(request.node, "rep_call", None)
    if rep is not None and rep.failed:
        ARTIFACTS.mkdir(exist_ok=True)
        name = screenshot_name(f"{request.node.nodeid}-{vp}")
        try:
            pg.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=False)
        except Exception:  # noqa: BLE001
            pass
    context.close()
