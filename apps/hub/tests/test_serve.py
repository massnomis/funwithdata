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
    assert unknown["data_unknown"] is True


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
    assert got["data_unknown"] is False
    assert "2026-09-17" in got["data_note"]
    old = serve.interpret_data({**meta, "archive_retrieved": "2026-10-01T00:00:00+00:00"}, _now())
    assert old["data_stale"] is True
    missing = serve.interpret_data({**meta, "archive_retrieved": None}, _now())
    assert missing["data_unknown"] is True


def test_price_pipeline_health():
    doc = {
        "status": "healthy",
        "newest_file": "2026-12-22T07:20:00+00:00",
        "total_chains": 78,
        "counts": {"Fresh": 66, "Late": 6},
    }
    got = serve.interpret_data(doc, _now())
    assert got["data_age_s"] == 2400 and got["data_stale"] is False
    assert got["data_unknown"] is False
    assert "66 of 78" in got["data_note"]
    assert "data_degraded" not in got
    assert serve.interpret_data({**doc, "status": "warning"}, _now())["data_degraded"]
    assert serve.interpret_data({**doc, "newest_file": None}, _now())["data_unknown"] is True


def test_oldest_feed_scope_is_reported_separately_from_whole_site_data():
    doc = {
        "at": "2026-12-19T06:29:49+00:00",
        "note": "oldest of 67 live chain feeds",
        "stale_after_s": 129600,
    }
    got = serve.interpret_data(doc, _now())
    assert got["data_scope"] == "oldest_feed"
    assert got["data_age_s"] > 0
    assert serve.interpret_data({**doc, "note": "newest price file"}, _now())["data_scope"] is None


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
        {
            "feed_stopped": True,
            "feed_late": True,
            "feed_unhealthy_since": "2026-12-23T13:00:00+00:00",
        },
        _now(),
    )
    assert late["data_degraded"] and late["data_label"] == "feed running late"
    assert "running late since 2026-12-23T13:00:00+00:00" in late["data_note"]
    # Late alone, before the ten-minute alert, is not shown as a fault.
    early = serve.interpret_data({"feed_stopped": False, "feed_late": True}, _now())
    assert early["data_label"] == "feed ok" and "data_degraded" not in early


def test_failed_health_check_is_not_reported_as_live(monkeypatch):
    monkeypatch.setattr(serve, "_fetch_json", lambda url: None)
    site = {"id": "x", "url": "https://x.example/", "data_url": "https://x.example/h"}
    missing = serve.data_status(site)
    assert missing.get("data_degraded") is None
    assert missing["data_unknown"] is True
    assert serve.data_status({**site, "health_required": True})["data_degraded"]


def test_reachable_site_with_missing_freshness_is_unknown(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(
            serve,
            "data_status",
            lambda site, now=None: {"data_note": "freshness not published", "data_unknown": True},
        )
        _, _, body = _get(httpd, "/api/status")
        bus = json.loads(body)["sites"]["bus"]
        assert bus["state"] == "unknown"
        assert bus["data_unknown"] is True
    finally:
        httpd.shutdown()


def test_healthy_bus_map_is_not_unknown_without_a_timestamp():
    got = serve.interpret_data({"feed_stopped": False, "feed_late": False}, _now())
    assert got["data_label"] == "feed ok"
    assert got["data_unknown"] is False


def test_degraded_site_state(tmp_path, monkeypatch):
    httpd, _ = _start(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(serve, "data_status", lambda site, now=None: {"data_degraded": True})
        _, _, body = _get(httpd, "/api/status")
        assert json.loads(body)["sites"]["bus"]["state"] == "degraded"
    finally:
        httpd.shutdown()


def test_verified_sites_are_not_planned_and_have_health():
    cfg = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in cfg["sites"]}
    for site_id in ("nadlan2", "supermarket2", "busmap"):
        assert not by_id[site_id].get("planned")
        assert by_id[site_id]["data_url"].startswith(by_id[site_id]["url"])
    assert "degraded: {en:'Data issue'" in (ROOT / "index.html").read_text(encoding="utf-8")


def _hub_html() -> str:
    return (ROOT / "index.html").read_text(encoding="utf-8")


def test_hub_keeps_guidance_at_topic_level_and_caps_measure():
    html = _hub_html()
    # One "which app?" cue per topic; cards show only their own description.
    assert 'class="use"' not in html
    assert "const USE = " not in html
    assert "pick: 'See where buses are now: Stride Explorer. Plan a trip: Bus Map.'" in html
    assert "line-height:1.45;max-width:62ch}" in html
    assert ".grid>article:only-child{grid-column:1;max-width:40rem}" in html


def test_hub_control_names_are_label_in_name_compatible_and_marked():
    html = _hub_html()
    assert 'aria-label="${esc(`Open פתחו ${site.name} in a new tab`)}"' in html
    assert 'aria-label="${esc(`Preview תצוגה of ${site.name}`)}"' in html
    assert "bi('Open', 'פתחו')" in html
    assert "pairHtml({en:'Preview', he:'תצוגה'})" in html
    assert 'aria-label="Skip to sites דלגו לאתרים"' in html
    assert 'aria-label="Recheck status of all sites · בדקו את כל האתרים"' in html
    assert 'aria-label="Source code קוד המקור"' in html


def test_hub_reduced_motion_uses_a_still_indicator():
    html = _hub_html()
    assert (
        "@media (prefers-reduced-motion:reduce){.spin{animation:none;"
        "border-color:var(--amber);background:var(--amber)}}" in html
    )
    assert "animation-duration:2.4s" not in html


def test_hub_summary_excludes_unknown_and_says_late_feed():
    html = _hub_html()
    assert "stateOf(s) !== 'sign-in' && stateOf(s) !== 'unknown'" in html
    assert "issue(freshUnknown, 'site has unknown data freshness'" in html
    assert "issue(otherUnknown, 'site has unknown status'" in html
    assert "issue(late, 'site has delayed live data', 'sites have delayed live data'," in html
    assert "site is slow" not in html
    assert "late feed" not in html and "late feeds" not in html
    assert "site has delayed live data" in html and "sites have delayed live data" in html
    assert (
        "'feed running late': {en:'Live data is running late', he:'הנתונים החיים מתעכבים'}" in html
    )


def test_hub_names_the_oldest_price_source_not_a_whole_stale_site():
    html = _hub_html()
    assert "info(s).data_scope === 'oldest_feed'" in html
    assert "enHead: n => n === 1 ? '1 old price source'" in html
    assert "1 site has an older price source" in html
    assert "sites have older price sources" in html
    assert "` (${spanText(info(s).data_age_s)} old)`" in html
    assert "'Oldest price source updated '" in html
    assert "מקור המחירים הישן ביותר עודכן" in html
    # Plain language, not the old feed jargon.
    assert "older feed" not in html and "Oldest feed" not in html


def test_hub_ages_only_suitable_states_and_uses_singular_units():
    html = _hub_html()
    # Down, redirect and sign-in labels fall through to LABEL[st] with no age.
    assert "if (st === 'up') {" in html
    assert "{en: 'Updated ' + ageP.en, he: 'עודכן ' + ageP.he}" in html
    assert "{en: 'Not updated for ' + span.en, he: 'לא עודכן לפני ' + span.he}" in html
    assert "return {en: count(n, 'hour', 'hours'), he: countHe(n, 'שעה', 'שעות')};" in html
    assert "return {en: count(n, 'day', 'days'), he: countHe(n, 'יום', 'ימים')};" in html
    assert "return {en: count(n, 'min', 'min'), he: countHe(n, 'דקה', 'דקות')};" in html
    assert "function spanParts(seconds)" in html
    assert "+ ' hours'" not in html and "+ ' days'" not in html


def test_hub_says_the_button_only_rechecks_status():
    html = _hub_html()
    assert ">Recheck status</span>" in html
    assert ">Refresh</button>" not in html
    assert "Try Refresh" not in html
    assert "Recheck the sites' status; previews stay as they are" in html
    assert 'aria-label="Recheck status of all sites · בדקו את כל האתרים"' in html
    assert "Recheck status of all sites" in html
    assert "בדקו את כל האתרים" in html
    # Loading never disables or rewrites the visible button label, so keyboard focus stays put.
    assert "$('refresh').disabled = true" not in html
    assert "$('refresh').textContent = 'Checking…'" not in html
    assert "$('refresh').classList.add('busy');" in html


def test_hub_has_a_polite_status_live_region_and_polling_does_not_touch_focus():
    html = _hub_html()
    assert 'id="status-live" role="status" aria-live="polite" aria-atomic="true"' in html
    assert "setInterval(() => loadStatus(false), 30000);" in html
    assert "$('refresh').addEventListener('click', () => loadStatus(true));" in html
    assert "if (statusBusy) return;" in html
    assert "Status refreshed." in html
    assert "Site status updated." in html


def test_hub_short_phone_layout_tightens_without_hiding_guidance():
    html = _hub_html()
    assert "@media (max-width:760px) and (max-height:720px)" in html
    assert ".summary .chip{min-height:44px;margin-top:6px" in html
    assert ".pick{margin:0 0 6px;font-size:12.5px;line-height:1.3}" in html
    assert "align-items:start;" in html
    # All phones <=760px, not only short ones, keep the dot on the first line, keep
    # 44px links, and fold any summary naming more than one troubled site.
    phone = html[
        html.index(".summary .chip{grid-column:1/-1") : html.index("@media (max-width:360px)")
    ]
    assert (
        ".summary .chip{grid-column:1/-1;margin-top:8px;align-items:flex-start;padding:8px 14px;min-height:44px;font-size:13px;line-height:1.25}"
        in html
    )
    assert ".summary .chip.many .problem{display:none}" in phone
    assert ".summary .chip.many .compact{display:block}" in phone
    assert "min-height:92px" not in html
    assert ".summary .chip a{min-height:28px}" not in html
    assert ".status .dot{margin-top:6px}" in html
    assert "const many = trouble > 1;" in html
    assert "const multi =" not in html
    assert "count(trouble, 'site needs attention', 'sites need attention')" in html
    assert "countHe(trouble, 'אתר דורש תשומת לב', 'אתרים דורשים תשומת לב')" in html


def test_hub_explains_that_each_site_has_its_own_update_schedule():
    html = _hub_html()
    assert "Each project publishes on its own schedule" in html
    assert "A site is flagged only after its own schedule is overdue." in html


def test_hub_hides_preview_for_down_sites_even_after_status_loads():
    html = _hub_html()
    assert "en: 'Preview is unavailable while the site is not responding.'," in html
    assert "he: 'התצוגה המקדימה אינה זמינה בזמן שהאתר אינו מגיב.'," in html
    # The card description above already says what the site is; do not repeat it.
    assert "text: site.desc + ' Preview is unavailable" not in html
    assert "site is down ? '<br>The preview is hidden" not in html
    assert "function armPreviews()" in html
    assert "if (st === 'down' && frame) {" in html
    assert "peek.hidden = !canPreview;" in html
    assert "frameRemoved" in html
    assert "data-src" not in html


def test_hub_status_details_are_an_accessible_description_not_hover_title():
    html = _hub_html()
    assert 'aria-describedby="tech-${esc(site.id)}"' in html
    assert 'id="tech-${esc(site.id)}"' in html
    assert 'title="${esc(tip)}"' not in html
    assert ".querySelector('.status').title" not in html
    assert "function techPair(site)" in html
    assert "desc.innerHTML = pairHtml(techPair(s))" in html


def test_hub_preview_focus_handling_and_dom_order():
    html = _hub_html()
    assert "live.focus({preventScroll: true});" in html
    assert 'aria-expanded="false" aria-controls="preview-${esc(site.id)}"' in html
    assert "function closePreview(" in html
    assert "function setPeekState(" in html
    assert "btn.setAttribute('aria-expanded', next);" in html
    assert "hadFrameFocus" in html
    assert (
        "(peek.hidden ? el.querySelector('a.btn.main') : peek)?.focus({preventScroll: true});"
        in html
    )
    assert "const focusLost = (frameRemoved && hadFrameFocus)" in html
    # Preview follows the Open link, stays visible as a toggle, and the iframe is appended after the card top.
    assert "${bi('Open', 'פתחו')}</a>${canEmbed ? `<button class=\"peek\"" in html
    assert "btn.hidden = true" not in html
    assert "article.append(live);" in html
    assert "live.id = 'preview-' + site.id;" in html


def test_hub_announces_recovery_after_a_failed_status_check():
    html = _hub_html()
    assert 'id="status-live" role="status" aria-live="polite" aria-atomic="true"' in html
    assert "Site status is back." in html and "מצב האתרים חזר." in html
    assert "recovered = lastLoadFailed;" in html
    assert "lastLoadFailed = true;" in html
    assert "announceStatus(manual, recovered)" in html
    assert "if (!manual && !recovered) {" in html


def test_hub_dynamic_copy_is_bilingual_with_marked_rtl_spans():
    html = _hub_html()
    assert "const bi = (enHtml, heHtml) => {" in html
    assert 'class="bi-en" lang="en" dir="ltr"' in html
    assert 'class="bi-he he" lang="he" dir="rtl"' in html
    assert "bi-sep" not in html
    assert "function pairHtml(pair)" in html
    assert "function labelPair(site)" in html
    assert "title: {en:'Not responding right now', he:'לא מגיב כרגע'}," in html
    assert "לא מצליחים לבדוק את האתרים כרגע" in html
    assert "האתרים עצמם עשויים עדיין לעבוד" in html
    assert '<p lang="he" dir="rtl">כל פרויקט מפרסם' in html
    assert 'aria-label="Source code קוד המקור"' in html
    assert 'aria-label="Try again נסו שוב"' in html


def test_hub_keeps_nadlan_2_together_in_hebrew_at_320px():
    html = _hub_html()
    assert ".pick bdi{white-space:nowrap}" in html
    assert "<bdi>Nadlan&nbsp;2.</bdi>" in html
    assert "<bdi>Nadlan 2</bdi>" not in html


def test_hub_keeps_english_pick_punctuation_inside_the_ltr_isolate():
    html = _hub_html()
    assert "</bdi>." not in html
    for name in (
        "Stride Explorer.",
        "Bus Map.",
        "Sky over Israel.",
        "Sky Radar.",
        "Supermarket Explorer.",
        "Basket Map.",
        "Israel Property Prices.",
        "Nadlan&nbsp;2.",
        "Mapping Aliyah.",
    ):
        assert f"<bdi>{name}</bdi>" in html
