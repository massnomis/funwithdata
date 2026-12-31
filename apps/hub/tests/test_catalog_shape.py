"""Catalog shape and status-failure coverage beyond test_serve.py.

The committed catalog is the hub's contract: serve.py probes every
``url``, fetches every ``data_url``, builds the CSP frame list from
``embed`` sites and keys status by ``id``, while the page renders
``name``/``desc``/``emoji`` and groups by ``group``. A malformed entry
(duplicate id, orphan group, missing url, a private site in a public
group) would not fail loudly -- it would silently overwrite a status,
drop a card, or publish an owner-only site. These tests pin the shape
so a catalog edit that breaks the contract fails here first.

Status failures are pinned at the unit level: probe() classification
(up / redirect / sign-in / down), unreadable freshness documents, a
corrupt catalog file, and _check_site never raising. Invented
example.invalid hosts only -- no network.
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))

# Every key the page or server reads. `source` is optional (per-card
# source line); anything else in the committed catalog is a typo that
# would be silently ignored, so it must be added here deliberately.
ALLOWED_SITE_KEYS = {
    "id", "group", "emoji", "name", "desc", "source",
    "url", "data_url", "health_required", "embed", "planned", "geolocation",
}
REQUIRED_SITE_KEYS = {"id", "group", "emoji", "name", "desc", "url", "data_url", "embed"}


def test_catalog_top_level_shape():
    assert set(CATALOG) == {"groups", "sites"}
    assert isinstance(CATALOG["groups"], list) and CATALOG["groups"]
    assert isinstance(CATALOG["sites"], list) and CATALOG["sites"]
    group_ids = [g["id"] for g in CATALOG["groups"]]
    assert len(group_ids) == len(set(group_ids)), "duplicate group id"
    for group in CATALOG["groups"]:
        assert re.fullmatch(r"[a-z0-9-]+", group["id"]), group
        assert isinstance(group["title"], str) and group["title"].strip()
        assert isinstance(group["lead"], str) and len(group["lead"].strip()) >= 20
        assert not group.get("private"), "committed catalog must stay public"


def test_every_site_has_the_fields_the_hub_reads():
    site_ids = [s["id"] for s in CATALOG["sites"]]
    # Status is keyed by id: a duplicate would silently overwrite a card.
    assert len(site_ids) == len(set(site_ids)), "duplicate site id"
    names = [s["name"] for s in CATALOG["sites"]]
    assert len(names) == len(set(names)), "duplicate site name"
    group_ids = {g["id"] for g in CATALOG["groups"]}
    for site in CATALOG["sites"]:
        assert REQUIRED_SITE_KEYS <= set(site), site["id"]
        assert set(site) <= ALLOWED_SITE_KEYS, f"{site['id']}: unknown keys {set(site) - ALLOWED_SITE_KEYS}"
        assert "private" not in site, f"{site['id']}: owner-only sites belong in sites.private.json"
        assert re.fullmatch(r"[a-z0-9]+", site["id"]), site["id"]
        assert site["group"] in group_ids, f"{site['id']}: orphan group {site['group']!r}"
        assert isinstance(site["emoji"], str) and 1 <= len(site["emoji"]) <= 3
        assert isinstance(site["name"], str) and site["name"].strip()
        assert isinstance(site["desc"], str) and len(site["desc"].strip()) >= 40
        assert isinstance(site["embed"], bool)
        for flag in ("health_required", "planned", "geolocation"):
            if flag in site:
                assert isinstance(site[flag], bool), f"{site['id']}.{flag}"
        if "source" in site:
            assert isinstance(site["source"], str) and len(site["source"].strip()) >= 20
    # No empty group headings on the page.
    used = {s["group"] for s in CATALOG["sites"]}
    assert used == group_ids


def test_catalog_urls_are_https_ziondata_and_unique():
    urls = [s["url"] for s in CATALOG["sites"]]
    assert len(urls) == len(set(urls)), "two cards link to the same page"
    for site in CATALOG["sites"]:
        for field in ("url", "data_url"):
            parts = urlsplit(site[field])
            assert parts.scheme == "https", f"{site['id']}.{field}"
            assert parts.hostname == "ziondata.link" or parts.hostname.endswith(".ziondata.link"), (
                f"{site['id']}.{field}: {parts.hostname}"
            )
            assert not parts.username and not parts.password and not parts.port
        # Freshness documents are fetched server-side; a fragment never
        # reaches the server, so one in data_url is a copy-paste error.
        assert not urlsplit(site["data_url"]).fragment, site["id"]
    # Shared freshness documents are deliberate and only these: Zion
    # Transport reads the Bus Map status, Hot Streets is a view inside
    # Nadlan and reads its meta.json. Any other sharing means a card is
    # reporting another project's age.
    by_data_url = {}
    for site in CATALOG["sites"]:
        by_data_url.setdefault(site["data_url"], set()).add(site["id"])
    shared = {frozenset(ids) for ids in by_data_url.values() if len(ids) > 1}
    assert shared == {frozenset({"busmap", "buses"}), frozenset({"nadlan2", "hotstreets"})}


def test_catalog_lead_count_matches_listings():
    # The lead counts projects; Hot Streets is a view inside Nadlan, so
    # listings = lead number + 1. Adding a project without updating the
    # lead (and the page's directory line) fails here.
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13}
    lead = CATALOG["groups"][0]["lead"].lower()
    stated = next((n for word, n in words.items() if lead.startswith(word + " ")), None)
    assert stated is not None, f"lead does not start with a count: {lead!r}"
    assert len(CATALOG["sites"]) == stated + 1
    by_id = {s["id"]: s for s in CATALOG["sites"]}
    assert by_id["hotstreets"]["data_url"] == by_id["nadlan2"]["data_url"]
    assert urlsplit(by_id["hotstreets"]["url"]).fragment == "/streets"


# --- status failures -------------------------------------------------------


class _Resp:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


class _Opener:
    """Stand-in for serve._OPENER: returns a response or raises, no network."""

    def __init__(self, outcome):
        self.outcome = outcome
        self.urls = []

    def open(self, req, timeout=None):
        self.urls.append(req.full_url if hasattr(req, "full_url") else req)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def _http_error(code, location=None):
    headers = {"Location": location} if location else {}
    return urllib.error.HTTPError("https://x.example/", code, "err", headers, None)


def test_probe_classifies_up_redirect_signin_and_down(monkeypatch):
    site = {"id": "x", "url": "https://x.example/"}
    cases = [
        (_Resp(200), "up", 200),
        (_Resp(204), "up", 204),
        (_http_error(301, "https://x.example/new"), "redirect", 301),
        (_http_error(302, "https://team.cloudflareaccess.com/login"), "sign-in", 302),
        (_http_error(404), "down", 404),
        (_http_error(503), "down", 503),
    ]
    for outcome, state, code in cases:
        monkeypatch.setattr(serve, "_OPENER", _Opener(outcome))
        got = serve.probe(site)
        assert (got["state"], got["code"]) == (state, code), outcome
        assert isinstance(got["ms"], int) and got["ms"] >= 0


def test_probe_network_failure_is_down_with_error_name(monkeypatch):
    site = {"id": "x", "url": "https://x.example/"}
    for exc in (urllib.error.URLError("no dns"), TimeoutError("slow"), ConnectionResetError()):
        monkeypatch.setattr(serve, "_OPENER", _Opener(exc))
        got = serve.probe(site)
        assert got["state"] == "down" and got["code"] is None and got["ms"] is None
        assert got["error"] == type(exc).__name__


def test_probe_planned_site_is_never_contacted(monkeypatch):
    class _Boom:
        def open(self, *args, **kwargs):
            raise AssertionError("planned site must not be probed")

    monkeypatch.setattr(serve, "_OPENER", _Boom())
    got = serve.probe({"id": "x", "url": "https://x.example/", "planned": True})
    assert got == {"state": "planned", "code": None, "ms": None}


def test_fetch_json_failures_are_none_not_exceptions(monkeypatch):
    ok = _Opener(_Resp(200, b'{"ok": true}'))
    monkeypatch.setattr(serve, "_OPENER", ok)
    assert serve._fetch_json("https://x.example/f.json") == {"ok": True}
    for outcome in (
        _Resp(500, b'{"ok": true}'),          # non-2xx body is not data
        _Resp(200, b"not json"),
        _Resp(200, b"\xff\xfe invalid utf-8"),
        urllib.error.URLError("down"),
        TimeoutError("slow"),
    ):
        monkeypatch.setattr(serve, "_OPENER", _Opener(outcome))
        assert serve._fetch_json("https://x.example/f.json") is None, outcome


def test_data_status_without_data_url_and_with_unreadable_doc(monkeypatch):
    assert serve.data_status({"id": "x", "url": "https://x.example/"}) == {}
    # A freshness endpoint that answers with a JSON list/string instead of
    # an object is unreadable: age unknown, never live, never a crash.
    for doc in (["x"], "text", 42):
        monkeypatch.setattr(serve, "_fetch_json", lambda url, doc=doc: doc)
        got = serve.data_status(
            {"id": "x", "url": "https://x.example/", "data_url": "https://x.example/f.json"}
        )
        assert got["data_note"] == "unreadable"
        assert got["data_age_unknown"] is True and got["data_stale"] is False


def test_check_site_never_raises_and_degraded_beats_stale(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime(2026, 12, 22, 10, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
    site = {"id": "x", "url": "https://x.example/"}

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(serve, "probe", boom)
    monkeypatch.setattr(serve, "data_status", lambda s, n=None: {})
    assert serve._check_site(site, now)["state"] == "down"

    monkeypatch.setattr(serve, "probe", lambda s: {"state": "up", "code": 200, "ms": 1})
    monkeypatch.setattr(serve, "data_status", boom)
    got = serve._check_site(site, now)
    assert got["state"] == "up" and got["data_note"] == "unreadable"
    assert got["data_age_unknown"] is True

    # Degraded outranks stale; neither relabels a site that is not up.
    monkeypatch.setattr(
        serve, "data_status",
        lambda s, n=None: {"data_degraded": True, "data_stale": True},
    )
    assert serve._check_site(site, now)["state"] == "degraded"
    monkeypatch.setattr(serve, "probe", lambda s: {"state": "down", "code": 503, "ms": 1})
    assert serve._check_site(site, now)["state"] == "down"
    monkeypatch.setattr(serve, "probe", lambda s: {"state": "redirect", "code": 301, "ms": 1})
    assert serve._check_site(site, now)["state"] == "redirect"


def test_interpret_data_future_and_invalid_stale_limit():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime(2026, 12, 22, 10, 0, tzinfo=ZoneInfo("Asia/Jerusalem"))
    # Clock skew / a future build stamp: age is negative, not stale.
    future = serve.interpret_data(
        {"at": "2026-12-22T10:05:00+02:00", "stale_after_s": 600}, now
    )
    assert future["data_age_s"] == -300 and future["data_stale"] is False
    # A non-numeric stale limit falls back to the default instead of crashing.
    got = serve.interpret_data(
        {"at": "2026-12-22T09:00:00+02:00", "stale_after_s": "soon"}, now
    )
    assert got["data_age_s"] == 3600 and got["data_stale"] is True  # default 900s


# --- catalog file failures / private-site leak -----------------------------


def _write_catalog(tmp_path, public, private=None):
    (tmp_path / "sites.json").write_text(json.dumps(public), encoding="utf-8")
    if private is not None:
        (tmp_path / "sites.private.json").write_text(json.dumps(private), encoding="utf-8")


def test_private_site_in_public_group_is_not_published(tmp_path, monkeypatch):
    # llms.txt already treats a site-level private flag as owner-only;
    # the public catalog, status, sitemap and CSP frame list must too.
    _write_catalog(
        tmp_path,
        {
            "groups": [{"id": "public", "title": "Public", "lead": "Public sites here."}],
            "sites": [
                {"id": "open", "group": "public", "name": "Open",
                 "url": "https://open.example/", "embed": True},
                {"id": "hidden", "group": "public", "name": "Hidden", "private": True,
                 "url": "https://hidden.example/", "embed": True},
            ],
        },
        {
            "groups": [{"id": "owner", "title": "Owner", "private": True}],
            "sites": [
                {"id": "dash", "group": "owner", "name": "Dash",
                 "url": "https://dash.example/", "embed": False},
            ],
        },
    )
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    public_ids = {s["id"] for s in serve.load_config(False)["sites"]}
    assert public_ids == {"open"}
    owner_ids = {s["id"] for s in serve.load_config(True)["sites"]}
    assert owner_ids == {"open", "hidden", "dash"}
    assert "hidden.example" not in serve.sitemap_xml().decode()
    assert "hidden.example" not in serve.llms_txt().decode()
    assert serve.embed_origins() == ["https://open.example"]


def test_corrupt_or_missing_catalog_degrades_to_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    assert serve.load_config(False) == {"groups": [], "sites": []}
    (tmp_path / "sites.json").write_text("{not json", encoding="utf-8")
    assert serve.load_config(False) == {"groups": [], "sites": []}
    (tmp_path / "sites.json").write_text('["a", "list"]', encoding="utf-8")
    assert serve.load_config(False) == {"groups": [], "sites": []}
    # A corrupt private file must not take the public catalog down with it.
    _write_catalog(
        tmp_path,
        {"groups": [{"id": "g", "title": "G", "lead": "x" * 25}],
         "sites": [{"id": "a", "group": "g", "name": "A",
                    "url": "https://a.example/", "embed": True}]},
    )
    (tmp_path / "sites.private.json").write_text("{broken", encoding="utf-8")
    assert {s["id"] for s in serve.load_config(True)["sites"]} == {"a"}


def test_merge_private_catalog_dedupes_by_id_first_wins():
    base = {"groups": [{"id": "g", "title": "Public"}],
            "sites": [{"id": "a", "group": "g", "name": "Public A"}]}
    extra = {"groups": [{"id": "g", "title": "Shadow"}, {"id": "o", "title": "Owner"}],
             "sites": [{"id": "a", "group": "o", "name": "Shadow A"},
                       {"id": "b", "group": "o", "name": "B"}]}
    merged = serve._merge(base, extra)
    assert [g["title"] for g in merged["groups"]] == ["Public", "Owner"]
    assert [(s["id"], s["name"]) for s in merged["sites"]] == [("a", "Public A"), ("b", "B")]
    # The committed catalog itself has no duplicate ids to merge away.
    counts = Counter(s["id"] for s in CATALOG["sites"])
    assert max(counts.values()) == 1
