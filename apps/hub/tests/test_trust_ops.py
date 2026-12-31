"""Trust/ops contract: headers everywhere, honest health, named sources.

Pins what a visitor, a monitor and the next maintainer rely on:
security headers on every response (including 404s and framework
errors), a CSP whose frame list is exactly the embeddable catalog
origins, a health endpoint that goes red on a broken catalog instead
of blessing an empty directory, footer attribution naming every
upstream source in the catalog, no-JavaScript links that match the
catalog, and status-failure wording that never dresses a failed check
up as live. Invented hosts and a local server only -- no network.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")

EXPECTED_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "strict-origin-when-cross-origin",
    "cross-origin-opener-policy": "same-origin",
}


def _start(tmp_path, monkeypatch, catalog=None, page="<title>hub</title>"):
    (tmp_path / "index.html").write_text(page, encoding="utf-8")
    if catalog is not None:
        (tmp_path / "sites.json").write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.delenv("HUB_OWNER_TOKEN", raising=False)
    serve._cache["public"] = {"at": 0.0, "data": None, "refreshing": False}
    serve._cache["private"] = {"at": 0.0, "data": None, "refreshing": False}
    # Health and headers must never probe the listed sites.
    monkeypatch.setattr(
        serve, "probe", lambda site: (_ for _ in ()).throw(AssertionError("probed"))
    )
    httpd = serve.ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _request(httpd, method, path, host="ziondata.link"):
    conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request(method, path, headers={"Host": host})
    resp = conn.getresponse()
    body = resp.read()
    headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, headers, body


def _catalog():
    return {
        "groups": [{"id": "g", "title": "G", "lead": "Public sites listed here."}],
        "sites": [
            {"id": "open", "group": "g", "name": "Open",
             "url": "https://open.example/", "embed": True},
            {"id": "plain", "group": "g", "name": "Plain",
             "url": "https://plain.example/", "embed": False},
        ],
    }


def _assert_security_headers(headers):
    for name, value in EXPECTED_HEADERS.items():
        assert headers[name] == value, name
    csp = headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "base-uri 'self'" in csp
    assert "form-action 'none'" in csp
    assert headers["strict-transport-security"].startswith("max-age=")
    assert "camera=()" in headers["permissions-policy"]
    # No Python version fingerprint.
    assert "Python" not in headers.get("server", "")


def test_security_headers_on_every_response(tmp_path, monkeypatch):
    httpd = _start(tmp_path, monkeypatch, _catalog())
    try:
        for method, path in [
            ("GET", "/"),
            ("GET", "/sites.json"),
            ("GET", "/api/health"),
            ("GET", "/robots.txt"),
            ("GET", "/llms.txt"),
            ("GET", "/sitemap.xml"),
            ("GET", "/favicon.ico"),
            ("GET", "/no-such-page"),
            ("HEAD", "/"),
            ("POST", "/"),  # unsupported method: framework 501
        ]:
            status, headers, _ = _request(httpd, method, path)
            _assert_security_headers(headers)
        status, headers, _ = _request(httpd, "GET", "/", host="www.ziondata.link")
        assert status == 301
        _assert_security_headers(headers)
        status, _, body = _request(httpd, "POST", "/")
        assert status == 501
        assert b"Python" not in body and b"<html" not in body.lower()
    finally:
        httpd.shutdown()


def test_permissions_policy_geolocation_scoped_to_flagged_embeds():
    # Samuel approved 2026-12-31: hub previews of sites that actually
    # use navigator.geolocation may ask for location; all other embeds
    # stay blocked, never "*".
    expected = {
        f"{urlsplit(s['url']).scheme}://{urlsplit(s['url']).netloc}"
        for s in CATALOG["sites"] if s.get("embed") and s.get("geolocation")
    }
    assert expected == {
        "https://bus2.ziondata.link",
        "https://bus.ziondata.link",
        "https://weather.ziondata.link",
    }
    assert set(serve.geolocation_origins()) == expected
    pp = serve.permissions_policy()
    assert pp.startswith("camera=(), microphone=(), geolocation=(self ")
    for origin in expected:
        assert f'"{origin}"' in pp
    assert pp.endswith("), payment=()")
    assert "*" not in pp
    # Iframe delegation mirrors the same catalog flag.
    assert "site.geolocation ? ' allow=\"geolocation\"' : ''" in PAGE
    assert "live.allow = frame.getAttribute('allow')" in PAGE


def test_csp_frame_src_is_exactly_the_embed_origins(tmp_path, monkeypatch):
    httpd = _start(tmp_path, monkeypatch, _catalog())
    try:
        _, headers, _ = _request(httpd, "GET", "/")
        csp = headers["content-security-policy"]
        frame_src = next(p.strip() for p in csp.split(";") if "frame-src" in p)
        assert frame_src == "frame-src https://open.example"
        assert "*" not in csp
        assert "'unsafe-eval'" not in csp
        # The page is one file with inline script/style; that is the only
        # reason unsafe-inline appears, and it is documented in README.md.
        assert "script-src 'self' 'unsafe-inline'" in csp
        assert "connect-src 'self'" in csp
    finally:
        httpd.shutdown()


def test_committed_csp_frames_match_committed_catalog():
    origins = {
        f"{urlsplit(s['url']).scheme}://{urlsplit(s['url']).netloc}"
        for s in CATALOG["sites"]
        if s.get("embed")
    }
    assert set(serve.embed_origins()) == origins
    assert all(o.endswith(".ziondata.link") for o in origins)


def test_health_ok_reports_count_without_probing(tmp_path, monkeypatch):
    httpd = _start(tmp_path, monkeypatch, _catalog())
    try:
        status, headers, body = _request(httpd, "GET", "/api/health")
        assert status == 200
        assert json.loads(body) == {"ok": True, "sites": 2, "status_checked": None}
        assert headers["cache-control"] == "no-store"
    finally:
        httpd.shutdown()


def test_health_goes_red_on_broken_or_empty_catalog(tmp_path, monkeypatch):
    for catalog in (None, {"groups": [], "sites": []}):
        httpd = _start(tmp_path, monkeypatch, catalog)
        try:
            status, _, body = _request(httpd, "GET", "/api/health")
            assert status == 503
            payload = json.loads(body)
            assert payload["ok"] is False and payload["sites"] == 0
        finally:
            httpd.shutdown()
    (tmp_path / "sites.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    code, payload = serve.health()
    assert code == 503 and payload["ok"] is False


def test_health_reports_last_status_check_time(tmp_path, monkeypatch):
    httpd = _start(tmp_path, monkeypatch, _catalog())
    try:
        serve._cache["public"]["data"] = {"checked": "2026-12-29T08:00:00+02:00",
                                          "sites": {}}
        status, _, body = _request(httpd, "GET", "/api/health")
        assert status == 200
        assert json.loads(body)["status_checked"] == "2026-12-29T08:00:00+02:00"
    finally:
        httpd.shutdown()


# --- attribution / link integrity -------------------------------------------


def test_footer_names_every_upstream_source_in_the_catalog():
    footer = PAGE.split('<footer id="about">', 1)[1].split("</footer>", 1)[0]
    assert '<dt data-i18n="aboutAttributionT">Attribution</dt>' in footer
    # Every source named on a card must be recognisable in the footer list.
    for token in (
        "open-bus", "Ministry of Transport GTFS",
        "Open Israeli Supermarkets API",
        "adsb.lol", "OpenSky Network", "adsbdb",
        "Israel Airports Authority", "CBS", "data.gov.il",
        "Israel Tax Authority", "nadlan.gov.il",
        "Survey of Israel", "GovMap",
    ):
        assert token in footer, token
    # Naming a source is not claiming its licence.
    assert "grants no rights in upstream data" in footer
    assert "licensed" not in footer.lower()


def test_nojs_links_match_the_catalog_exactly():
    noscript = PAGE.split("<noscript>", 1)[1].split("</noscript>", 1)[0]
    links = re.findall(r'href="([^"]+)"', noscript)
    # Same set as the catalog (the no-JS list is in canonical-first topic
    # order, the catalog is not), with no duplicates and none missing.
    assert len(links) == len(set(links))
    assert set(links) == {s["url"] for s in CATALOG["sites"]}


def test_sitemap_and_llms_list_every_catalog_site():
    sitemap = serve.sitemap_xml().decode()
    llms = serve.llms_txt().decode()
    for site in CATALOG["sites"]:
        assert site["url"] in sitemap, site["id"]
        assert site["url"] in llms, site["id"]
    assert "attribution to ziondata.link" in llms


def test_data_url_host_matches_card_host_except_shared_views():
    # A card must not report another project's freshness. The only
    # cross-host data_url is Zion Transport reading the Bus Map status
    # (same bus feed, canonical site); Hot Streets shares Nadlan's host.
    cross_host = {
        s["id"]
        for s in CATALOG["sites"]
        if urlsplit(s["data_url"]).hostname != urlsplit(s["url"]).hostname
    }
    assert cross_host == {"buses"}


# --- status-failure rendering contract ---------------------------------------


def test_status_failure_wording_never_claims_live():
    # First-load status failure: statuses hidden, links still work.
    assert "their status isn\\'t shown. The links below still work" in PAGE
    # Refresh failure keeps the last good status and says whose it is.
    assert "this is the status from ${lastGood}. The links below still work" in PAGE
    # Unknown age/state are named, never dressed up as live.
    assert "'Age unknown'" in PAGE and "'Status unknown'" in PAGE
    # Catalog failure is a plain message with a way back, not a spinner.
    assert "The list of sites didn't load" in PAGE
    assert 'id="retry"' in PAGE
    # Both fetches have a deadline so a hung connection reaches those states.
    assert PAGE.count("AbortController") == 2
    assert PAGE.count("10000") >= 2


def test_readme_documents_run_test_deploy_and_schema():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "serve.py", "pytest apps/hub/tests", "/api/health", "/api/status",
        "sites.json", "data_url", "health_required", "embed",
        "Rollback", "Attribution", "Age unknown",
    ):
        assert token in readme, token
    # Env var names are documented; values never are.
    assert "HUB_OWNER_TOKEN" in readme
