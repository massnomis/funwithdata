"""The hub must not publish owner-only sites, and the pages need the security headers."""

from __future__ import annotations

import json
import sys
import threading
from datetime import timedelta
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
    serve._cache["public"] = {"at": 0.0, "data": None, "refreshing": False}
    serve._cache["private"] = {"at": 0.0, "data": None, "refreshing": False}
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
    httpd, path: str, host: str = "ziondata.link", token: str | None = None,
    extra: dict | None = None,
) -> tuple[int, dict, bytes]:
    headers = {"Host": host, **(extra or {})}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
    conn.request("GET", path, headers=headers)
    resp = conn.getresponse()
    body = resp.read()
    header_map = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, header_map, body


def _status_ready(httpd, path="/api/status", token=None):
    """Status refreshes in the background; poll until no site is still checking."""
    import time as _time

    deadline = _time.time() + 5
    while True:
        status, headers, body = _get(httpd, path, token=token)
        data = json.loads(body)
        if all(s.get("state") != "unknown" for s in data["sites"].values()):
            return status, headers, body
        assert _time.time() < deadline, "status never finished checking"
        _time.sleep(0.02)


def test_shell_short_cache_etag_304_data_not_shell_cached(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        status, headers, _ = _get(httpd, "/")
        assert status == 200
        assert headers["cache-control"] == (
            "public, max-age=120, stale-while-revalidate=600"
        )
        assert headers["etag"]
        status, headers2, body = _get(
            httpd, "/", extra={"If-None-Match": headers["etag"]}
        )
        assert status == 304 and body == b""
        assert headers2["cache-control"] == headers["cache-control"]
        _, sites_headers, _ = _get(httpd, "/sites.json")
        assert "stale-while-revalidate" not in sites_headers["cache-control"]
        _, health_headers, _ = _get(httpd, "/api/health")
        assert health_headers["cache-control"] == "no-store"
    finally:
        httpd.shutdown()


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

        status, _, body = _status_ready(httpd, "/api/status?all=1&token=wrong")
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

        status, headers, body = _status_ready(httpd, "/api/status", token="owner-token")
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


def _now():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime(2026, 12, 22, 10, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))


def test_static_build_metadata_gives_data_age():
    meta = {"archive_retrieved": "2026-12-08T09:25:32+00:00", "deals_through": "2026-09-17"}
    got = serve.interpret_data(meta, _now())
    assert got["data_at"] == "2026-12-08T09:25:32+00:00"
    assert got["data_stale"] is False
    assert "2026-09-17" in got["data_note"]
    old = serve.interpret_data({**meta, "archive_retrieved": "2026-10-01T00:00:00+00:00"}, _now())
    assert old["data_stale"] is True


def test_deals_through_age_alerts_even_when_retrieval_is_fresh():
    # Retrieved yesterday, but the records stopped moving: the visitor date
    # is past the 120-day limit, so this is stale, with the reason named.
    meta = {"archive_retrieved": "2026-12-21T09:25:32+00:00", "deals_through": "2026-08-01"}
    got = serve.interpret_data(meta, _now())
    assert got["data_stale"] is True
    assert "143 days old" in got["data_note"] and "limit 120" in got["data_note"]
    # Exactly at the limit is still fresh; one day past it is not.
    at_limit = serve.interpret_data({**meta, "deals_through": "2026-08-24"}, _now())
    assert at_limit["data_stale"] is False
    past = serve.interpret_data({**meta, "deals_through": "2026-08-23"}, _now())
    assert past["data_stale"] is True


def test_deals_through_unreadable_or_future_is_degraded_never_fresh():
    base = {"archive_retrieved": "2026-12-21T09:25:32+00:00"}
    for bad in ("not-a-date", None, "2027-01-01"):
        got = serve.interpret_data({**base, "deals_through": bad}, _now())
        assert got["data_degraded"] is True, bad
        assert got["data_stale"] is False, bad


def test_price_pipeline_health():
    doc = {
        "status": "healthy",
        "newest_file": "2026-12-22T07:20:00+00:00",
        "total_chains": 78,
        "counts": {"Fresh": 66, "Late": 6},
    }
    got = serve.interpret_data(doc, _now())
    assert got["data_age_s"] == 2400 and got["data_stale"] is False
    assert "66 of 78" in got["data_note"]
    assert "data_degraded" not in got
    assert serve.interpret_data({**doc, "status": "warning"}, _now())["data_degraded"]


def test_planes_feed_is_behind_only_past_300s():
    def got(age_s):
        at = (_now() - timedelta(seconds=age_s)).isoformat()
        return serve.interpret_data({"fetched_at": at, "feed": {"state": "ok"}}, _now())

    assert got(240)["data_stale"] is False and got(240)["data_age_s"] == 240
    assert got(301)["data_stale"] is True
    assert got(240)["data_stale_after_s"] == 300


def _basket_doc():
    # _now() is 08:00 UTC. Ages of the dated feeds: 10, 60 and 180 minutes.
    return {
        "status": "healthy",
        "newest_file": "2026-12-22T07:50:00+00:00",
        "total_chains": 5,
        "counts": {"Fresh": 2, "No data": 2, "Stale": 1},
        "feeds": [
            {"last_update": "2026-12-22T07:50:00+00:00"},
            {"last_update": "2026-12-22T07:00:00+00:00"},
            {"last_update": "2026-12-22T05:00:00+00:00"},
            {"last_update": None},
            {"last_update": "not-a-date"},
        ],
    }


def test_basket_age_is_the_median_chain_feed_and_names_the_gaps():
    got = serve.interpret_data(_basket_doc(), _now())
    assert got["data_age_s"] == 3600 and got["data_stale"] is False
    assert got["data_note"] == (
        "pipeline healthy; 2 of 5 chain feeds fresh, 2 no data, 1 stale; "
        "age is median chain feed"
    )
    assert "data_degraded" not in got
    assert serve.interpret_data({**_basket_doc(), "status": "warning"}, _now())["data_degraded"]


def test_basket_age_falls_back_to_newest_file_without_dated_feeds():
    for feeds in (None, [], [{"last_update": None}]):
        got = serve.interpret_data({**_basket_doc(), "feeds": feeds}, _now())
        assert got["data_age_s"] == 600, feeds
        assert got["data_note"].endswith("age is of the newest file"), feeds


def test_live_bus_feed_health():
    ok = serve.interpret_data({"feed_stopped": False, "positions_stale": True}, _now())
    # positions_stale only means nobody has asked for a while; it is not a fault.
    assert ok["data_label"] == "feed ok" and "data_degraded" not in ok
    bad = serve.interpret_data(
        {"feed_stopped": True, "feed_unhealthy_since": "2026-12-22T06:03:55+00:00"}, _now()
    )
    assert bad["data_degraded"] and bad["data_label"] == "few or no buses reporting"


def test_late_bus_feed_says_late_not_empty():
    late = serve.interpret_data(
        {"feed_stopped": True, "feed_late": True, "feed_unhealthy_since": "2026-12-23T13:00:00+00:00"},
        _now(),
    )
    assert late["data_degraded"] and late["data_label"] == "feed running late"
    assert "running late since 2026-12-23T13:00:00+00:00" in late["data_note"]
    # Late alone, before the ten-minute alert, is not shown as a fault.
    early = serve.interpret_data({"feed_stopped": False, "feed_late": True}, _now())
    assert early["data_label"] == "feed ok" and "data_degraded" not in early


def test_frozen_late_flag_yields_to_fresh_pings():
    # _now() is 2026-12-22 10:00 IST = 08:00 UTC.
    fresh = serve.interpret_data(
        {
            "feed_stopped": True,
            "feed_late": True,
            "feed_unhealthy_since": "2026-12-22T05:00:00+00:00",
            "feed_newest_ping": "2026-12-22T07:58:00+00:00",
            "median_ping_age_s": 78,
        },
        _now(),
    )
    assert fresh["data_label"] == "reports ~1 min old" and "data_degraded" not in fresh
    # A fresh newest ping over an old median fleet is still late.
    ghost = serve.interpret_data(
        {
            "feed_stopped": True,
            "feed_late": True,
            "feed_newest_ping": "2026-12-22T07:58:00+00:00",
            "median_ping_age_s": 1145,
        },
        _now(),
    )
    assert ghost["data_degraded"] and ghost["data_label"] == "feed running late"


def test_ok_false_is_degraded_before_age_limit():
    got = serve.interpret_data(
        {
            "ok": False,
            "at": "2026-12-22T07:55:00+00:00",
            "stale_after_s": 900,
            "note": "open services not answering; see services",
        },
        _now(),
    )
    assert got["data_degraded"] is True
    assert got["data_label"] == "upstream not answering"
    assert got["data_stale"] is False  # age alone had not crossed the limit


def test_failed_health_check_is_not_reported_as_live(monkeypatch):
    monkeypatch.setattr(serve, "_fetch_json", lambda url: None)
    site = {"id": "x", "url": "https://x.example/", "data_url": "https://x.example/h"}
    assert serve.data_status(site).get("data_degraded") is None
    assert serve.data_status({**site, "health_required": True})["data_degraded"]


def test_degraded_site_state(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(serve, "data_status", lambda site, now=None: {"data_degraded": True})
        _, _, body = _status_ready(httpd)
        assert json.loads(body)["sites"]["bus"]["state"] == "degraded"
    finally:
        httpd.shutdown()


def test_verified_sites_are_not_planned_and_have_health():
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in cfg["sites"]}
    for site_id in ("nadlan2", "supermarket2", "busmap"):
        assert not by_id[site_id].get("planned")
        assert by_id[site_id]["data_url"].startswith(by_id[site_id]["url"])
    assert "degraded:'Degraded'" in (ROOT / "index.html").read_text(encoding="utf-8")


def test_unknown_freshness_is_named_not_live(monkeypatch):
    now = _now()
    # No readable timestamp, in any of the shapes sites publish: age is unknown.
    for doc in (
        {"at": None, "note": "no live chain feed", "stale_after_s": 3600},
        {"at": "not-a-date", "stale_after_s": 3600},
        {"status": "healthy", "newest_file": None, "total_chains": 3, "counts": {}},
        {"fetched_at": None, "feed": {"state": "ok"}},
        "not a document",
    ):
        got = serve.interpret_data(doc, now)
        assert got["data_age_unknown"] is True, doc
        assert got["data_stale"] is False
    # A known age, and the bus feed's known health, are not "unknown".
    fresh = serve.interpret_data({"at": "2026-12-22T09:55:00+02:00", "stale_after_s": 3600}, now)
    assert fresh["data_age_unknown"] is False
    assert serve.interpret_data({"feed_stopped": False}, now)["data_age_unknown"] is False
    # A freshness document that does not answer at all is unknown too.
    monkeypatch.setattr(serve, "_fetch_json", lambda url: None)
    site = {"id": "x", "url": "https://x.example/", "data_url": "https://x.example/f.json"}
    assert serve.data_status(site)["data_age_unknown"] is True


def test_status_never_waits_for_probes(tmp_path, monkeypatch):
    import time as _time

    httpd, _ = _start(monkeypatch, tmp_path)
    release = threading.Event()
    try:
        def slow_probe(site):
            release.wait(5)
            return {"state": "up", "code": 200, "ms": 1}

        monkeypatch.setattr(serve, "probe", slow_probe)
        started = _time.time()
        status, _, body = _get(httpd, "/api/status")
        assert _time.time() - started < 1.0  # cold: partial answer, probes run behind it
        assert status == 200
        assert json.loads(body)["sites"]["bus"]["state"] == "unknown"
        release.set()
        _, _, body = _status_ready(httpd)
        assert json.loads(body)["sites"]["bus"]["state"] == "up"
        # Expired cache: the last known answer returns at once while it refreshes.
        serve._cache["public"]["at"] = 0.0
        release.clear()
        started = _time.time()
        _, _, body = _get(httpd, "/api/status")
        assert _time.time() - started < 1.0
        assert json.loads(body)["sites"]["bus"]["state"] == "up"
        release.set()
    finally:
        release.set()
        httpd.shutdown()


def test_status_probes_sites_in_parallel(tmp_path, monkeypatch):
    import time as _time

    cfg = {
        "groups": [{"id": "public", "title": "Public"}],
        "sites": [
            {"id": f"s{i}", "group": "public", "name": f"S{i}",
             "url": f"https://s{i}.example/", "data_url": f"https://s{i}.example/f.json",
             "embed": True}
            for i in range(6)
        ],
    }
    (tmp_path / "sites.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    serve._cache["public"] = {"at": 0.0, "data": None, "refreshing": False}

    def slow(site, *args):
        _time.sleep(0.4)
        return {"state": "up", "code": 200, "ms": 1} if not args else {"data_age_unknown": True}

    monkeypatch.setattr(serve, "probe", lambda site: slow(site))
    monkeypatch.setattr(serve, "data_status", lambda site, now=None: slow(site, now))
    started = _time.time()
    serve.status()  # partial answer immediately
    deadline = started + 5
    while serve._cache["public"]["data"] is None:
        assert _time.time() < deadline
        _time.sleep(0.02)
    # 6 sites x (probe + freshness) at 0.4s each is 4.8s sequentially, ~0.8s in parallel.
    assert _time.time() - started < 2.5
    sites = serve._cache["public"]["data"]["sites"]
    assert all(s["state"] == "up" and s["data_age_unknown"] for s in sites.values())


def test_page_never_calls_unknown_age_or_redirect_live():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "Age unknown" in page
    assert "redirect:'Redirecting'" in page
    assert "redirect:'Live'" not in page
    assert "countsLine(live)" in page  # counts by state, not a blanket claim
    assert "AbortController" in page
    # Duplicate pairs get a guide line; no sibling is removed.
    assert "Which one?" in page
    for site_id in ("buses", "busmap", "planes", "flights", "supermarkets",
                    "supermarket2", "nadlan", "nadlan2"):
        assert f"'{site_id}'" in page


def test_secondary_sites_are_canonical_first_and_legacy_stays_linked():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in cfg["sites"]}
    order = [s["id"] for s in cfg["sites"]]
    pairs = [
        # (canonical id, legacy id, canonical name, legacy name, canonical url, legacy url)
        ("busmap", "buses", "Bus Map", "Zion Transport",
         "https://bus2.ziondata.link/", "https://bus.ziondata.link/"),
        ("supermarket2", "supermarkets", "Basket Map", "Supermarket Explorer",
         "https://supermarket2.ziondata.link/", "https://supermarkets.ziondata.link/"),
        ("nadlan2", "nadlan", "Nadlan", "Israel Property Prices",
         "https://nadlan2.ziondata.link/", "https://nadlan.ziondata.link/"),
    ]
    for canonical, legacy, canonical_name, legacy_name, canonical_url, legacy_url in pairs:
        # Canonical first in the page layout and in the catalogue.
        assert page.index(f"'{canonical}'") < page.index(f"'{legacy}'")
        assert order.index(canonical) < order.index(legacy)
        # Guide and card copy say start here / canonical; legacy is labelled, not dropped.
        assert f"Start here: {canonical_name} is the canonical" in page
        assert f"{legacy_name} is the deeper legacy explorer" in page
        assert "still linked here" in page
        assert by_id[canonical]["name"] == canonical_name
        assert by_id[canonical]["desc"].startswith("Start here: the canonical")
        assert by_id[legacy]["name"] == legacy_name
        assert by_id[legacy]["desc"].startswith("Deeper legacy explorer:")
        assert by_id[canonical]["url"] == canonical_url
        assert by_id[legacy]["url"] == legacy_url
    assert "Bus Map (prototype)" not in page
    assert "Bus Map (prototype)" not in json.dumps(cfg)


def test_site_list_load_has_a_deadline_so_it_cannot_stick_on_checking():
    # The first fetch builds the whole page; without a deadline a hung
    # connection leaves "Checking the sites…" over an empty main forever,
    # with no error and no retry. It must abort into the Try again state,
    # like the status check already does.
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    init = page[page.index("async function init()"):page.index("function start()")]
    assert "fetch('/sites.json'" in init
    assert "AbortController" in init
    assert "signal: abort.signal" in init
    assert "setTimeout(() => abort.abort(), 10000)" in init
    assert "clearTimeout(deadline)" in init
    assert "Try again" in page


def test_bus_feed_shows_median_report_age():
    got = serve.interpret_data(
        {"feed_stopped": False, "feed_newest_ping": "2026-12-22T07:59:30+00:00",
         "median_ping_age_s": 126},
        _now(),
    )
    assert got["data_age_s"] == 126
    assert got["data_label"] == "reports ~2 min old"
    assert got["data_stale"] is False
    old = serve.interpret_data(
        {"feed_stopped": False, "median_ping_age_s": 1100}, _now())
    assert old["data_stale"] is True


def test_llms_txt_lists_public_sites_with_attribution_and_polite_use(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        status, headers, body = _get(httpd, "/llms.txt")
        text = body.decode("utf-8")
        assert status == 200
        assert headers["content-type"].startswith("text/plain")
        assert headers["cache-control"] == "public, max-age=3600"
        assert "https://bus.example/" in text
        assert "secret.example" not in text and "dash.example" not in text
        assert "Reuse and attribution" in text
        assert "Polite use" in text
        assert "robots.txt" in text
        assert text.startswith("# Zion Data")
        # HEAD returns the headers without a body.
        conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        conn.request("HEAD", "/llms.txt", headers={"Host": "ziondata.link"})
        resp = conn.getresponse()
        head_body = resp.read()
        conn.close()
        assert resp.status == 200 and head_body == b""
    finally:
        httpd.shutdown()


def test_hub_has_trust_strip_about_data_and_nojs_answer():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    public = [s for s in cfg["sites"] if not s.get("private") and s.get("url")]
    # Trust strip: plain text, never colour alone.
    for field in ("Source:", "Data as of:", "Coverage:", "Caveat:"):
        assert field in page
    assert f"the {len(public)} listings in the hub catalog" in page
    # Static first screen: headline answer and an example before any script runs.
    pre_script = page[:page.index("<script>")]
    assert "What is ziondata.link?" in pre_script
    assert "directory of 12 open-data projects" in pre_script
    assert "https://mcp.ziondata.link/" in pre_script
    assert "claude mcp add --transport http ziondata https://mcp.ziondata.link/mcp" in page
    example = pre_script.index("<strong>Example:</strong>")
    assert 'href="https://bus2.ziondata.link/"' in pre_script[example:]
    for site in public:
        assert site["url"] in pre_script
    # About this data: source, vintage, unit, caveats, citation, limits.
    about = page[page.index('<footer id="about">'):page.index("</footer>")]
    for item in ("Source", "Vintage", "Unit", "Caveats", "Citation", "What this can't tell you"):
        assert item in about


def test_status_summary_counts_by_state_without_raw_http():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    # Summary is counts by state, never a blanket all-up-to-date claim.
    assert "function countsLine(live)" in page
    assert "live now" in page and "on schedule" in page and "age unknown" in page
    assert "sites are responding" not in page
    # Visitor hover text carries no raw response code or timing.
    tip = page[page.index("function techTip"):page.index("// Counts by state")]
    assert "HTTP" not in tip and "info.ms" not in tip and "info.code" not in tip

def test_busmap_card_embeds_because_bus2_allows_hub_framing():
    # Samuel approved 2026-12-31 loosening bus2 framing over a link-only
    # card (reverses PR #303): bus2.ziondata.link now sends
    # `Content-Security-Policy: frame-ancestors 'self' https://ziondata.link`
    # and no X-Frame-Options (bus-map-prototype PR #58), so the hub Preview
    # iframe paints. Preview stays click-to-load, never auto-loaded.
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    busmap = {s["id"]: s for s in cfg["sites"]}["busmap"]
    assert busmap["url"] == "https://bus2.ziondata.link/"
    assert busmap["data_url"] == "https://bus2.ziondata.link/api/status"
    assert busmap["embed"] is True
    assert "https://bus2.ziondata.link" in serve.embed_origins()
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    # A non-embedded card must not claim the site asks for a sign-in.
    assert "It asks you to sign in" not in page
    assert "This site does not allow a preview here." in page
