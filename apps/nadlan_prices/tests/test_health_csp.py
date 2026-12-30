"""Real /health, honest 404s and the CSP, through the FileResponse seam."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import health_csp  # noqa: E402


@pytest.fixture()
def installed(monkeypatch, tmp_path):
    responses = pytest.importorskip("starlette.responses")
    FileResponse = responses.FileResponse
    monkeypatch.setattr(FileResponse, "__call__", FileResponse.__call__)
    monkeypatch.setattr(FileResponse, "_nadlan_health_csp", False, raising=False)
    index = tmp_path / "static" / "index.html"
    index.parent.mkdir()
    index.write_text("<html><head><title>app</title></head></html>", encoding="utf-8")
    asset = tmp_path / "static" / "app.js"
    asset.write_text("console.log(1)", encoding="utf-8")
    assert health_csp.install()
    assert health_csp.install()  # second call is a no-op
    return FileResponse, index, asset


def _call(response, path="/", method="GET"):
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

    scope = {"type": "http", "method": method, "path": path, "headers": []}
    asyncio.run(asyncio.wait_for(response(scope, receive, send), timeout=10))
    start = next(m for m in sent if m["type"] == "http.response.start")
    headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], headers, body


def test_health_answers_json_not_the_shell(installed, tmp_path, monkeypatch):
    FileResponse, index, _ = installed
    fresh = tmp_path / "freshness.json"
    at = datetime.now(UTC) - timedelta(days=40)
    fresh.write_text(json.dumps({"at": at.isoformat(), "stale_after_s": 2592000}))
    monkeypatch.setattr(health_csp, "_FRESHNESS", fresh)
    for path in ("/health", "/healthz", "/health/"):
        status, headers, body = _call(FileResponse(str(index)), path)
        assert status == 200
        assert headers["content-type"] == "application/json"
        assert headers["cache-control"] == "no-store"
        payload = json.loads(body)
        assert payload == {"status": "ok", "data_at": at.isoformat(), "data_stale": True}
        assert b"<html" not in body
    status, _, body = _call(FileResponse(str(index)), "/health", method="HEAD")
    assert status == 200 and body == b""
    status, _, _ = _call(FileResponse(str(index)), "/health", method="POST")
    assert status == 405


def test_health_payload_survives_missing_or_bad_freshness(tmp_path, monkeypatch):
    monkeypatch.setattr(health_csp, "_FRESHNESS", tmp_path / "nope.json")
    assert health_csp.health_payload() == {
        "status": "ok",
        "data_at": None,
        "data_stale": None,
    }
    bad = tmp_path / "freshness.json"
    bad.write_text('{"at": 123, "note": "secret-ish"}')
    monkeypatch.setattr(health_csp, "_FRESHNESS", bad)
    payload = health_csp.health_payload()
    assert payload["data_at"] is None and "note" not in payload


def test_unknown_address_is_404_not_shell(installed):
    FileResponse, index, _ = installed
    for path in ("/nope-xyz", "/town/haifa", "/static/js/missing.js"):
        status, headers, body = _call(FileResponse(str(index)), path)
        assert status == 404, path
        assert body == b"Not found\n"
        assert "content-security-policy" in headers


def test_root_shell_carries_csp_and_still_serves(installed):
    FileResponse, index, _ = installed
    status, headers, body = _call(FileResponse(str(index)), "/")
    assert status == 200 and b"<title>app</title>" in body
    csp = headers["content-security-policy"]
    assert csp == health_csp.CSP
    for directive in (
        "default-src 'self'",
        "object-src 'none'",
        "frame-ancestors 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "connect-src 'self' ws: wss:",
        "fonts.googleapis.com",
        "basemaps.cartocdn.com",
    ):
        assert directive in csp, directive
    # No wildcard sources anywhere: every origin is named.
    assert " *" not in csp and "'unsafe-inline' *" not in csp


def test_static_assets_pass_through_untouched(installed):
    FileResponse, _, asset = installed
    status, _, body = _call(FileResponse(str(asset)), "/static/app.js")
    assert status == 200 and body == b"console.log(1)"
    # Even at an odd address, a real file is a real file.
    status, _, body = _call(FileResponse(str(asset)), "/app/static/freshness.json")
    assert status == 200 and body == b"console.log(1)"


def test_staticfiles_root_index_gets_csp_and_unknown_404(installed, tmp_path, monkeypatch):
    """The root page bypasses FileResponse.__call__ via StaticFiles."""
    _, index, _ = installed
    staticfiles = pytest.importorskip("starlette.staticfiles")
    StaticFiles = staticfiles.StaticFiles
    monkeypatch.setattr(StaticFiles, "file_response", StaticFiles.file_response)
    monkeypatch.setattr(StaticFiles, "_nadlan_health_csp", False, raising=False)
    # install() is idempotent via FileResponse flag; clear it to re-wrap.
    responses = pytest.importorskip("starlette.responses")
    monkeypatch.setattr(responses.FileResponse, "_nadlan_health_csp", False, raising=False)
    assert health_csp.install()
    files = StaticFiles(directory=str(tmp_path / "static"))
    stat = index.stat()
    root = files.file_response(
        str(index), stat, {"type": "http", "method": "GET", "path": "/", "headers": []}
    )
    assert root.status_code == 200
    assert root.headers["content-security-policy"] == health_csp.CSP
    missing = files.file_response(
        str(index), stat, {"type": "http", "method": "GET", "path": "/nope", "headers": []}
    )
    assert missing.status_code == 404


def test_serve_installs_health_after_preview(monkeypatch):
    import types

    import serve

    events = []
    monkeypatch.setattr(
        serve.site_polish, "install_preview", lambda p: events.append("preview") or True
    )
    monkeypatch.setattr(serve.health_csp, "install", lambda: events.append("health") or True)
    cli = types.ModuleType("streamlit.web.cli")
    cli.main = lambda: events.append("cli")
    web = types.ModuleType("streamlit.web")
    web.cli = cli
    streamlit = types.ModuleType("streamlit")
    streamlit.web = web
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setitem(sys.modules, "streamlit.web", web)
    monkeypatch.setitem(sys.modules, "streamlit.web.cli", cli)
    serve.main(["--server.port", "8760"])
    assert events == ["preview", "health", "cli"]
