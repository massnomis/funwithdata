"""The static first-screen shell: what the page says before JavaScript runs."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import site_polish  # noqa: E402

APP = ROOT / "app.py"
PREVIEW_PY = ROOT / "preview.py"


def _shell_text() -> str:
    tree = ast.parse(PREVIEW_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHELL_TEXT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("SHELL_TEXT not defined in preview.py")


def test_shell_names_what_it_does_sources_and_licences():
    text = _shell_text()
    for needle in (
        "What homes in Israel really sold for",
        "average sale prices and rents by town and neighbourhood",
        "history since 1998",
        "declared closed sale prices and reported rents",
        "Israel Tax Authority (nadlan.gov.il)",
        "republished by over.org.il",
        "OpenStreetMap contributors (ODbL)",
        "mitar.co.il (CC BY 4.0)",
        "Central Bureau of Statistics",
        "Nadlan 2",
        "nadlan2.ziondata.link",
        "medians instead of averages",
    ):
        assert needle in text, needle


def test_shell_dates_figures_honestly_without_a_hardcoded_date_or_count():
    text = _shell_text()
    assert "Asking prices are not closing prices" in text
    assert "an average is not an appraisal" in text
    assert "too few sales are shown without a figure, never guessed" in text
    assert "refreshes its figures about once a month" in text
    assert "shows the release and data-as-of dates when it loads" in text
    # A static shell cannot know today's release date or coverage count; it
    # must not hardcode one (or a current-era year) that silently rots.
    assert not re.search(r"\b20\d\d\b", text)
    assert not re.search(r"\b\d{1,3},\d{3}\b", text)


def test_app_passes_shell_and_page_carries_retry_and_noscript():
    source = APP.read_text(encoding="utf-8")
    assert "site_polish.apply(preview.PREVIEW)" in source
    assert "shell=SHELL_TEXT" in PREVIEW_PY.read_text(encoding="utf-8")
    preview = site_polish.Preview(
        title="Israel Property Prices",
        description="Home prices across Israel.",
        url="https://nadlan.ziondata.link",
        shell=_shell_text(),
    )
    page = site_polish.inject(
        '<!doctype html><html><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        preview,
    )
    assert "ziondata-shell" in page
    assert "Israel Tax Authority" in page
    assert "try again" in page
    assert "<noscript>" in page


def test_serve_installs_preview_before_streamlit_starts(monkeypatch):
    """The first page after a restart must carry the shell: app.py only runs
    once a browser opens a session, so serve.py installs the preview first."""
    import types

    import preview as preview_mod
    import serve

    events = []
    monkeypatch.setattr(
        site_polish,
        "install_preview",
        lambda p: events.append(("install", p)) or True,
    )
    cli = types.ModuleType("streamlit.web.cli")
    cli.main = lambda: events.append(("cli", list(serve.sys.argv)))
    web = types.ModuleType("streamlit.web")
    web.cli = cli
    streamlit = types.ModuleType("streamlit")
    streamlit.web = web
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setitem(sys.modules, "streamlit.web", web)
    monkeypatch.setitem(sys.modules, "streamlit.web.cli", cli)

    serve.main(["--server.port", "8760"])

    assert events[0] == ("install", preview_mod.PREVIEW)
    assert events[1][0] == "cli"
    argv = events[1][1]
    assert argv[:2] == ["streamlit", "run"]
    assert argv[2].endswith("app.py")
    assert argv[3:] == ["--server.port", "8760"]


def test_unit_starts_through_serve_so_shell_is_there_from_the_first_page():
    unit = (ROOT / "ops" / "systemd" / "nadlan.service").read_text(encoding="utf-8")
    exec_start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    assert "python serve.py" in exec_start
    assert "-m streamlit run" not in exec_start


def test_served_index_carries_title_summary_and_freshness_wording(tmp_path, monkeypatch):
    """Served output, not just inject(): Streamlit's index.html as a
    no-JavaScript visitor receives it, once the preview is installed."""
    import asyncio

    import pytest

    import preview as preview_mod

    responses = pytest.importorskip("starlette.responses")
    FileResponse = responses.FileResponse
    monkeypatch.setattr(FileResponse, "__call__", FileResponse.__call__)
    monkeypatch.setattr(FileResponse, "_ziondata_preview", False, raising=False)
    monkeypatch.setattr(site_polish._State, "page", None)
    monkeypatch.setattr(site_polish._State, "index_path", None)
    index = tmp_path / "static" / "index.html"
    index.parent.mkdir()
    index.write_text(
        '<!doctype html><html lang="en"><head><title>Streamlit</title></head>'
        '<body><div id="root"></div></body></html>',
        encoding="utf-8",
    )
    assert site_polish.install_preview(preview_mod.PREVIEW, str(index))

    sent = []
    done = asyncio.Event()
    delivered = False

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            done.set()

    scope = {"type": "http", "method": "GET", "path": "/", "headers": []}
    asyncio.run(
        asyncio.wait_for(FileResponse(str(index))(scope, receive, send), timeout=10)
    )
    body = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    ).decode("utf-8")
    assert "<title>Israel Property Prices</title>" in body
    assert "<title>Streamlit</title>" not in body
    assert 'id="ziondata-shell"' in body
    assert "What homes in Israel really sold for" in body
    assert "Israel Tax Authority (nadlan.gov.il)" in body
    assert "shows the release and data-as-of dates when it loads" in body
    assert "Loading" in body and "try again" in body
    assert "<noscript>" in body and "needs JavaScript" in body
