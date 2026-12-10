"""The hub must not publish owner-only sites, and the pages need the security headers."""

from __future__ import annotations

import json
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _write(tmp: Path) -> None:
    (tmp / "index.html").write_text("<!doctype html><title>hub</title>", encoding="utf-8")
    (tmp / "sites.json").write_text(
        json.dumps(
            {
                "groups": [
                    {"id": "public", "title": "Public"},
                    {"id": "leaked", "title": "Should stay hidden", "private": True},
                ],
                "sites": [
                    {
                        "id": "bus",
                        "group": "public",
                        "name": "Buses",
                        "url": "https://bus.example/",
                        "embed": True,
                    },
                    {
                        "id": "secret",
                        "group": "leaked",
                        "name": "Secret",
                        "url": "https://secret.example/",
                        "embed": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp / "sites.private.json").write_text(
        json.dumps(
            {
                "groups": [{"id": "owner", "title": "Owner", "private": True}],
                "sites": [
                    {
                        "id": "dash",
                        "group": "owner",
                        "name": "Dash",
                        "url": "https://dash.example/",
                        "embed": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _start(monkeypatch, tmp: Path, token: str = "owner-token"):
    _write(tmp)
    monkeypatch.setattr(serve, "ROOT", tmp)
    monkeypatch.setenv("HUB_OWNER_TOKEN", token)
    serve._cache["public"] = {"at": 0.0, "data": None}
    serve._cache["private"] = {"at": 0.0, "data": None}
    seen: list[str] = []

    def fake_probe(site: dict) -> dict:
        seen.append(site["id"])
        return {"state": "up", "code": 200, "ms": 1}

    monkeypatch.setattr(serve, "probe", fake_probe)
    httpd = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, seen


def _get(
    httpd, path: str, host: str = "ziondata.link", token: str | None = None
) -> tuple[int, dict, bytes]:
    headers = {"Host": host}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request("GET", path, headers=headers)
    resp = conn.getresponse()
    body = resp.read()
    header_map = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, header_map, body


def test_committed_catalog_has_no_private_group():
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    assert all(not group.get("private") for group in cfg["groups"])
    assert "targetedrlf" not in json.dumps(cfg)


def test_public_catalog_hides_private_groups_and_file(tmp_path, monkeypatch):
    httpd, seen = _start(monkeypatch, tmp_path)
    try:
        status, _, body = _get(httpd, "/sites.json?all=1")
        assert status == 200
        cfg = json.loads(body)
        ids = {site["id"] for site in cfg["sites"]}
        assert ids == {"bus"}
        assert "secret" not in ids and "dash" not in ids

        status, _, body = _get(httpd, "/api/status?all=1&token=wrong")
        assert status == 200
        assert set(json.loads(body)["sites"]) == {"bus"}
        assert seen == ["bus"]
    finally:
        httpd.shutdown()


def test_owner_token_reveals_private_file(tmp_path, monkeypatch):
    httpd, seen = _start(monkeypatch, tmp_path)
    try:
        status, _, body = _get(httpd, "/sites.json?token=owner-token")
        assert status == 200
        ids = {site["id"] for site in json.loads(body)["sites"]}
        # private:true in the public file, and sites.private.json, are both owner-only.
        assert ids == {"bus", "secret", "dash"}

        status, headers, body = _get(httpd, "/api/status", token="owner-token")
        assert status == 200
        assert "dash" in json.loads(body)["sites"]
        assert "dash" in seen
        assert headers["cache-control"] == "no-store"
    finally:
        httpd.shutdown()


def test_www_redirects_to_apex_and_security_headers(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        status, headers, _ = _get(httpd, "/sites.json?x=1", host="www.ziondata.link")
        assert status == 301
        assert headers["location"] == "https://ziondata.link/sites.json?x=1"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
        assert headers["strict-transport-security"].startswith("max-age=")

        status, headers, _ = _get(httpd, "/", host="ziondata.link")
        assert status == 200
        assert "bus.example" in headers["content-security-policy"]
        assert headers["referrer-policy"] == "strict-origin-when-cross-origin"

        status, _, body = _get(httpd, "/robots.txt")
        assert status == 200
        assert b"Sitemap: https://ziondata.link/sitemap.xml" in body
        status, _, body = _get(httpd, "/sitemap.xml")
        assert b"https://bus.example/" in body
        assert b"secret.example" not in body
        status, headers, body = _get(httpd, "/favicon.ico")
        assert (
            status == 200 and headers["content-type"] == "image/png" and body.startswith(b"\x89PNG")
        )
    finally:
        httpd.shutdown()


def test_freshness_marks_old_data_stale_and_explains_final_feed_words():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime(2026, 12, 10, 13, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
    fresh = serve.interpret_data(
        {"at": "2026-12-10T12:50:00+02:00", "note": "newest SIRI ping", "stale_after_s": 600},
        now,
    )
    assert fresh["data_stale"] is False and fresh["data_age_s"] == 600
    old = serve.interpret_data(
        {
            "fetched_at": "2026-12-10T09:55:31+00:00",
            "stale": True,
            "feed": {"state": "delayed"},
            "planes": [],
        },
        now,
    )
    assert old["data_stale"] is True
    assert "delayed" in old["data_note"]
    unknown = serve.interpret_data(
        {"at": None, "note": "no live chain feed", "stale_after_s": 3600}, now
    )
    assert unknown["data_stale"] is False and unknown["data_age_s"] is None


def test_owner_token_unset_never_authorizes(monkeypatch):
    monkeypatch.delenv("HUB_OWNER_TOKEN", raising=False)
    assert serve.owner_authorized("/sites.json?token=anything", {}) is False
    assert serve.owner_authorized("/sites.json", {"Authorization": "Bearer anything"}) is False
