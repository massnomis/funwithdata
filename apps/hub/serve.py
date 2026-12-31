"""ziondata.link front page on 127.0.0.1:8790.

Serves index.html, sites.json, and /api/status: every public site's URL is checked
(at most every TTL seconds, however many visitors there are) and reported as up,
redirecting, sign-in, down, degraded, stale, or planned. A site's ``data_url`` adds data age
or health; with ``health_required`` a failed health check means degraded. Standard library only.

The page works without this server too (static hosting): it then just shows the
sites without live status. A static host serves hub/sites.json as-is, so that
file must stay public. Owner-only sites live in hub/sites.private.json (not
committed) and are included only when HUB_OWNER_TOKEN matches.
"""

from __future__ import annotations

import base64
import copy
import hmac
import json
import logging
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
# 127.0.0.1 on the Mac, where the tunnel connects locally. Docker sets HUB_HOST=0.0.0.0.
HOST, PORT = os.environ.get("HUB_HOST", "127.0.0.1"), int(os.environ.get("HUB_PORT", "8790"))
TTL = 30.0
FETCH_TIMEOUT_S = 6.0
FETCH_ATTEMPTS = 2  # one bounded retry for a transient network/5xx failure
FETCH_RETRY_DELAY_S = 0.25
REFRESH_BACKOFF_BASE_S = 30.0
REFRESH_BACKOFF_MAX_S = 300.0
UA = "ziondata-hub/1.0"
TZ = ZoneInfo("Asia/Jerusalem")
# Nadlan deal records lag reality (82 days on the 2026-12-08 snapshot) and the
# archive snapshot itself is stale 30 days after retrieval, so the visitor-
# visible deals-through date gets 120 days: a normal monthly refresh never
# trips it, a missed one does. Same limit as
# apps/nadlan2/tools/check_freshness.py, which stays the standalone drill.
DEALS_THROUGH_MAX_AGE_DAYS = 120
APEX = "https://ziondata.link"
# HTML shell only: two fresh minutes at edge/browser, then stale while
# revalidating. Data endpoints below keep their own shorter/no-store rules.
SHELL_CACHE = "public, max-age=120, stale-while-revalidate=600"
log = logging.getLogger("hub")

# 16×16 mark. Browsers request /favicon.ico even when the page has a data-URI icon.
FAVICON_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAARklEQVR42mNg51djoAQz0NSAZ4ez"
    "/oMwWQbANBMyhCjN+AwhWjMuQ0jSjM0QkjWjG0I9Ayj2AlUCkSrRSJWERJWkTLfcCADq4ypIuziSIgAA"
    "AABJRU5ErkJggg=="
)

_lock = threading.Lock()
_cache: dict = {
    "public": {"at": 0.0, "data": None, "refreshing": False, "failures": 0, "next_attempt": 0.0},
    "private": {"at": 0.0, "data": None, "refreshing": False, "failures": 0, "next_attempt": 0.0},
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # report redirects instead of following them
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _median_feed_time(feeds: object) -> str | None:
    """Median ``last_update`` of the feeds that have a readable one, else None."""
    if not isinstance(feeds, list):
        return None
    times = []
    for feed in feeds:
        try:
            at = datetime.fromisoformat(str(feed["last_update"]))
        except (KeyError, TypeError, ValueError):
            continue
        times.append((at if at.tzinfo else at.replace(tzinfo=TZ)).timestamp())
    if not times:
        return None
    return datetime.fromtimestamp(statistics.median(times), TZ).isoformat()


def interpret_data(doc: dict, now: datetime) -> dict:
    """Age or health of one site's data document.

    Fits planes `/api/live`, the apps' freshness.json, nadlan2's data/meta.json, supermarket2's
    `/api/pipeline` and the bus map's `/api/status`.

    A missing or unreadable timestamp does not mark the site stale, but it is named
    ``data_age_unknown`` so the page never calls it live or up to date. A timestamp older
    than ``stale_after_s``, or a planes feed serving a stale snapshot, marks it stale.
    The bus feed publishes health instead of an age, so its age is not unknown.
    """
    if not isinstance(doc, dict):
        return {"data_note": "unreadable", "data_stale": False, "data_age_unknown": True,
                "data_stale_after_s": None}
    extra: dict = {}
    if "feed_stopped" in doc:
        # Bus map. Its newest ping only moves when a visitor loads positions, so no age is shown.
        stopped = bool(doc.get("feed_stopped"))
        # Cross-check a stopped/late flag against the pings the same document
        # reports: a flag can freeze on an old upstream while positions have
        # moved to a fresher source (live 2026-12-28: "late since 12:22 IST"
        # while the map's median ping was 78s). Fresh newest ping and, when
        # published, a fresh median mean the feed visitors get is not late.
        newest_raw = doc.get("feed_newest_ping")
        try:
            newest = datetime.fromisoformat(str(newest_raw)) if newest_raw else None
        except ValueError:
            newest = None
        if newest is not None and newest.tzinfo is None:
            newest = newest.replace(tzinfo=TZ)
        median = doc.get("median_ping_age_s")
        if (
            stopped
            and newest is not None
            and (now - newest).total_seconds() <= 600
            and (median is None or (isinstance(median, (int, float)) and median <= 600))
        ):
            stopped = False
        # Late: the newest minutes are empty, but the map still shows buses from a little earlier.
        late = stopped and bool(doc.get("feed_late"))
        since = doc.get("feed_unhealthy_since")
        at_raw, forced, stale_after = None, False, 0
        if late:
            label, note = "feed running late", f"live bus feed running late since {since}"
        elif stopped:
            label, note = "few or no buses reporting", f"live bus feed unhealthy since {since}"
        else:
            label, note = "feed ok", "live bus feed ok"
        extra["data_label"] = label
        extra["data_age_unknown"] = False
        extra["data_stale_after_s"] = 600
        if stopped:
            extra["data_degraded"] = True
        # Show the age a rider actually sees, not just "feed ok": the median
        # report age (live 2026-12-28 it was ~2 min on core while squares
        # served Stride at ~15 min, and the hub hid both numbers).
        if isinstance(median, (int, float)):
            extra["data_age_s"] = int(median)
            extra["data_stale"] = bool(stopped or median > 600)
            if not stopped:
                mins = max(1, round(median / 60))
                extra["data_label"] = f"reports ~{mins} min old"
                note = f"live bus feed ok; median bus report {int(median)}s old"
        if newest is not None:
            extra["data_at"] = newest.isoformat(timespec="seconds")
    elif "newest_file" in doc:
        # Price pipeline: age of the median chain feed. The newest file alone
        # would let one chain hide every late or silent one.
        forced, stale_after = False, 36 * 3600
        counts = doc.get("counts") or {}
        note = (
            f"pipeline {doc.get('status') or 'unknown'}; "
            f"{counts.get('Fresh', 0)} of {doc.get('total_chains')} chain feeds fresh"
        )
        at_raw = _median_feed_time(doc.get("feeds"))
        if at_raw:
            note += (f", {counts.get('No data', 0)} no data, {counts.get('Stale', 0)} stale; "
                     "age is median chain feed")
        else:
            at_raw = doc.get("newest_file")
            note += "; age is of the newest file"
        if doc.get("status") != "healthy":
            extra["data_degraded"] = True
    elif "archive_retrieved" in doc:
        # Static price build: same 30-day limit that nadlan publishes.
        at_raw, forced, stale_after = doc.get("archive_retrieved"), False, 30 * 86400
        note = f"deal archive snapshot; deals through {doc.get('deals_through') or 'unknown'}"
        # Retrieval can stay fresh while the records themselves stop moving
        # (upstream lag, a refresh that re-fetches the same archive), so the
        # date visitors see is judged too. An unreadable or future date is
        # degraded, never silently fresh.
        try:
            through = date.fromisoformat(str(doc.get("deals_through")))
        except ValueError:
            through = None
        if through is None:
            extra["data_degraded"] = True
            note += "; deals-through date unreadable"
        else:
            deals_age = (now.date() - through).days
            if deals_age < 0:
                extra["data_degraded"] = True
                note += "; deals-through date is in the future"
            elif deals_age > DEALS_THROUGH_MAX_AGE_DAYS:
                forced = True
                note += (f"; deals-through date is {deals_age} days old "
                         f"(limit {DEALS_THROUGH_MAX_AGE_DAYS})")
    elif "fetched_at" in doc and "feed" in doc:
        at_raw = doc.get("fetched_at")
        feed = doc.get("feed") or {}
        note = f"live feed {feed.get('state') or 'unknown'}"
        if doc.get("stale") or feed.get("state") in {"delayed", "down"}:
            forced = True
        else:
            forced = False
        # The positions publish about every 133-240 s (quota-paced collector).
        stale_after = 300
    else:
        at_raw = doc.get("at")
        note = str(doc.get("note") or "")
        forced = False
        if doc.get("ok") is False:
            # The site itself says its upstream is not answering (GovMap
            # live 2026-12-28: ok=false, services down, yet the hub said
            # "up" until the age crossed stale_after_s). Degraded now,
            # whatever the last-good timestamp's age.
            extra["data_degraded"] = True
            extra["data_label"] = "upstream not answering"
        try:
            stale_after = int(doc.get("stale_after_s") or 900)
        except (TypeError, ValueError):
            stale_after = 900
    at = None
    if at_raw:
        try:
            at = datetime.fromisoformat(str(at_raw))
        except ValueError:
            at = None
    if at is not None and at.tzinfo is None:
        at = at.replace(tzinfo=TZ)
    age = int((now - at).total_seconds()) if at is not None else None
    stale = forced or (age is not None and age > stale_after)
    return {
        "data_at": at.isoformat(timespec="seconds") if at is not None else None,
        "data_age_s": age,
        "data_note": note,
        "data_stale": stale,
        "data_age_unknown": age is None,
        # Additive: the limit the stale verdict used, so the page can say
        # "on schedule" only when a known limit actually covers the age.
        "data_stale_after_s": stale_after or None,
        **extra,
    }


def _fetch_json(url: str) -> dict | None:
    """Fetch one freshness document; one retry on a transient failure only.

    A 4xx or unreadable body is an answer, not a transient fault, so it is
    not retried. Every attempt has the same hard timeout.
    """
    for attempt in range(FETCH_ATTEMPTS):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with _OPENER.open(req, timeout=FETCH_TIMEOUT_S) as resp:
                if 500 <= resp.status < 600 and attempt + 1 < FETCH_ATTEMPTS:
                    pass  # transient: fall through to the retry below
                elif not (200 <= resp.status < 300):
                    return None
                else:
                    return json.loads(resp.read().decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        except Exception:
            if attempt + 1 >= FETCH_ATTEMPTS:
                return None
        time.sleep(FETCH_RETRY_DELAY_S)
    return None


def data_status(site: dict, now: datetime | None = None) -> dict:
    """Freshness for a site that publishes ``data_url``. Empty when it does not."""
    url = site.get("data_url")
    if not url:
        return {}
    doc = _fetch_json(url)
    if doc is None:
        if site.get("health_required"):
            return {
                "data_label": "health check failed",
                "data_note": "health check did not answer",
                "data_stale": False,
                "data_age_unknown": True,
                "data_degraded": True,
            }
        return {"data_note": "freshness not published", "data_stale": False,
                "data_age_unknown": True}
    return interpret_data(doc, now or datetime.now(TZ))


def probe(site: dict) -> dict:
    if site.get("planned"):
        return {"state": "planned", "code": None, "ms": None}
    started = time.time()
    location = None
    code = None
    for attempt in range(FETCH_ATTEMPTS):
        req = urllib.request.Request(site["url"], headers={"User-Agent": UA})
        try:
            with _OPENER.open(req, timeout=FETCH_TIMEOUT_S) as resp:
                code = resp.status
            break
        except (
            urllib.error.HTTPError
        ) as exc:  # redirects and errors arrive here (we do not follow redirects)
            code = exc.code
            location = exc.headers.get("Location")
            break  # an HTTP answer (even 5xx) is the site's state; do not retry it
        except Exception as exc:  # DNS, TLS, timeout, connection refused
            if attempt + 1 >= FETCH_ATTEMPTS:
                return {"state": "down", "code": None, "ms": None, "error": type(exc).__name__}
            time.sleep(FETCH_RETRY_DELAY_S)
    ms = round((time.time() - started) * 1000)
    if 300 <= code < 400:
        # Access sign-in pages redirect to a login host; any other redirect is just a redirect.
        state = "sign-in" if location and "cloudflareaccess" in location.lower() else "redirect"
    elif 200 <= code < 300:
        state = "up"
    else:
        state = "down"
    return {"state": state, "code": code, "ms": ms}


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("ignoring %s: %s", path.name, exc)
        return None
    return data if isinstance(data, dict) else None


def _merge(base: dict, extra: dict) -> dict:
    groups = list(base.get("groups") or [])
    sites = list(base.get("sites") or [])
    group_ids = {g.get("id") for g in groups}
    site_ids = {s.get("id") for s in sites}
    for group in extra.get("groups") or []:
        if group.get("id") not in group_ids:
            groups.append(group)
            group_ids.add(group.get("id"))
    for site in extra.get("sites") or []:
        if site.get("id") not in site_ids:
            sites.append(site)
            site_ids.add(site.get("id"))
    return {"groups": groups, "sites": sites}


def _public_view(cfg: dict) -> dict:
    """Drop private groups and private sites, including any left in sites.json.

    A site marked private is owner-only even inside a public group (the
    same rule llms.txt already applied); without this it would be served
    in the public catalog, probed by /api/status, listed in the sitemap
    and allowed as a CSP frame origin.
    """
    hidden = {g.get("id") for g in cfg.get("groups") or [] if g.get("private")}
    return {
        "groups": [g for g in cfg.get("groups") or [] if g.get("id") not in hidden],
        "sites": [
            s
            for s in cfg.get("sites") or []
            if s.get("group") not in hidden and not s.get("private")
        ],
    }


def load_config(show_private: bool = False) -> dict:
    """Public sites.json, plus sites.private.json only for an authorized owner view."""
    cfg = _read_json(ROOT / "sites.json") or {"groups": [], "sites": []}
    if show_private:
        extra = _read_json(ROOT / "sites.private.json")
        if extra:
            cfg = _merge(cfg, extra)
        return cfg
    return _public_view(cfg)


def owner_authorized(path: str, headers) -> bool:
    """True only when HUB_OWNER_TOKEN is set and the request presents the same value.

    The page sends it as ?token= (the owner view is a bookmark). Authorization: Bearer
    is accepted for a manual check. ?all=1 is not a credential.
    """
    expected = os.environ.get("HUB_OWNER_TOKEN", "").strip()
    if not expected:
        return False
    given = parse_qs(urlsplit(path).query).get("token", [""])[0]
    auth = headers.get("Authorization") or ""
    if auth.lower().startswith("bearer "):
        given = auth[7:].strip()
    if not given:
        return False
    return hmac.compare_digest(given.encode(), expected.encode())


def _check_site(site: dict, now: datetime) -> dict:
    """One site's HTTP state plus its data freshness. Never raises."""
    try:
        http = probe(site)
    except Exception as exc:  # probe() already catches network errors; belt and braces
        http = {"state": "down", "code": None, "ms": None, "error": type(exc).__name__}
    try:
        extra = data_status(site, now)
    except Exception as exc:
        log.warning("freshness check failed for %s: %s", site.get("id"), exc)
        extra = {"data_note": "unreadable", "data_stale": False, "data_age_unknown": True}
    if http.get("state") == "up" and extra.get("data_degraded"):
        http = {**http, "state": "degraded"}
    elif http.get("state") == "up" and extra.get("data_stale"):
        http = {**http, "state": "stale"}
    return {**http, **extra}


def _refresh(key: str, show_private: bool, slot: dict) -> None:
    """Probe every site in parallel and publish the snapshot. Runs off the request path."""
    try:
        sites = load_config(show_private)["sites"]
        now = datetime.now(TZ)
        with ThreadPoolExecutor(max_workers=max(1, min(16, len(sites)))) as pool:
            results = list(pool.map(lambda site: _check_site(site, now), sites))
        data = {
            "checked": now.isoformat(timespec="seconds"),
            "sites": {s["id"]: r for s, r in zip(sites, results, strict=True)},
        }
        with _lock:
            if _cache[key] is slot:  # a reset cache must not receive a stale refresh
                slot["data"] = data
                slot["at"] = time.time()
                slot["failures"] = 0
                slot["next_attempt"] = 0.0
    except Exception:
        # Keep serving the last good snapshot (labelled stale by status()),
        # but back off instead of re-probing every site on every request.
        log.exception("status refresh failed")
        with _lock:
            failures = int(slot.get("failures") or 0) + 1
            slot["failures"] = failures
            slot["next_attempt"] = time.time() + min(
                REFRESH_BACKOFF_MAX_S, REFRESH_BACKOFF_BASE_S * 2 ** (failures - 1)
            )
    finally:
        with _lock:
            slot["refreshing"] = False


def status(show_private: bool = False) -> dict:
    """Last known probe, refreshed in the background. Never waits for the sites.

    A cold cache answers with every site "unknown" (the page re-checks in seconds);
    an expired cache answers with the last known states while they refresh. Public
    requests never contact the owner-only URLs.
    """
    key = "private" if show_private else "public"
    now = time.time()
    with _lock:
        slot = _cache[key]
        age = now - slot["at"] if slot["data"] is not None else None
        fresh = age is not None and age < TTL
        if not fresh and not slot.get("refreshing") and now >= float(slot.get("next_attempt") or 0.0):
            slot["refreshing"] = True
            threading.Thread(
                target=_refresh, args=(key, show_private, slot), daemon=True
            ).start()
        if slot["data"] is not None:
            # Additive fields; a copy, so callers can never mutate the cache.
            # snapshot_stale means "past the TTL / refresh failing": the states
            # are the last good check, never dressed up as a fresh one.
            return {
                **copy.deepcopy(slot["data"]),
                "snapshot_age_s": int(age),
                "snapshot_stale": not fresh,
                "snapshot_refreshing": bool(slot.get("refreshing")),
                "snapshot_ttl_s": int(TTL),
            }
        refreshing = bool(slot.get("refreshing"))
    sites = load_config(show_private)["sites"]
    return {
        "checked": datetime.now(TZ).isoformat(timespec="seconds"),
        "snapshot_age_s": None,
        "snapshot_stale": True,
        "snapshot_refreshing": refreshing,
        "snapshot_ttl_s": int(TTL),
        "sites": {s["id"]: {"state": "unknown", "code": None, "ms": None} for s in sites},
    }

def health() -> tuple[int, dict]:
    """The hub's own liveness, for uptime monitoring. Never probes the sites.

    Healthy means the catalog loads with at least one public listing and the
    page file is readable. A corrupt or empty catalog is a 503, not a green
    check over an empty directory. ``status_checked`` reports the last
    completed background status check without triggering a new one.
    """
    sites = load_config(False)["sites"]
    page_ok = (ROOT / "index.html").is_file()
    with _lock:
        snapshot = _cache["public"]["data"]
    checked = snapshot.get("checked") if isinstance(snapshot, dict) else None
    ok = bool(sites) and page_ok
    return (200 if ok else 503), {
        "ok": ok,
        "sites": len(sites),
        "status_checked": checked,
    }


def embed_origins() -> list[str]:
    origins: list[str] = []
    for site in load_config(False)["sites"]:
        if not site.get("embed"):
            continue
        parts = urlsplit(site["url"])
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in origins:
            origins.append(origin)
    return origins


def geolocation_origins() -> list[str]:
    """Embed origins allowed geolocation in the hub preview.

    Samuel approved 2026-12-31: previews of sites that actually use
    navigator.geolocation (Bus Map near-me, Zion Transport, Weather)
    may ask for location; every other embed stays blocked. The
    catalog `geolocation` flag is the single source: it drives both
    this Permissions-Policy allowlist and the iframe allow attribute
    in index.html. Never "*".
    """
    origins: list[str] = []
    for site in load_config(False)["sites"]:
        if not site.get("embed") or not site.get("geolocation"):
            continue
        parts = urlsplit(site["url"])
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in origins:
            origins.append(origin)
    return origins


def permissions_policy() -> str:
    geo = " ".join(['self'] + [f'"{o}"' for o in geolocation_origins()])
    return f"camera=(), microphone=(), geolocation=({geo}), payment=()"


def content_security_policy() -> str:
    frames = " ".join(embed_origins()) or "'none'"
    return (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://static.cloudflareinsights.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        f"frame-src {frames}; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'none'; "
        "object-src 'none'"
    )


def security_headers() -> list[tuple[str, str]]:
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("X-Frame-Options", "DENY"),
        ("Content-Security-Policy", content_security_policy()),
        ("Permissions-Policy", permissions_policy()),
        ("Strict-Transport-Security", "max-age=31536000; includeSubDomains"),
        ("Cross-Origin-Opener-Policy", "same-origin"),
    ]


def robots_txt() -> bytes:
    return (f"User-agent: *\nAllow: /\n\nSitemap: {APEX}/sitemap.xml\n").encode()


def llms_txt() -> bytes:
    """Plain-text guide for LLMs and agents (https://llmstxt.org/ convention).

    Built from the public catalog so it can never list an owner-only site.
    """
    cfg = load_config(False)
    groups = {group["id"]: group.get("title", group["id"]) for group in cfg["groups"]}
    lines = [
        "# Zion Data",
        "",
        "> Small, independent data projects about Israel, served from ziondata.link.",
        "",
        "This file tells language models and agents what this site is, which public",
        "pages exist, how the data may be reused, and what polite use means here.",
        "",
        "## Reuse and attribution",
        "",
        "- Reuse of links, facts and figures is welcome where the source licence allows, with attribution to ziondata.link,",
        "  and to the data source each project's page names (for example an open transport",
        "  API, the Central Bureau of Statistics, or GovMap).",
        "- Do not present these projects as official statistics or as a live safety feed;",
        "  each site's own page and README state its source, caveats and age limits.",
        "- This directory is the front page only; the individual sites are separate projects.",
        "",
        "## Polite use",
        "",
        "- Read-only, moderate automated access; identify your client with a descriptive User-Agent.",
        "- Respect robots.txt and this site's limits: do not bulk-scrape, parallel-hammer,",
        "  or retry aggressively when a site is slow or returns an error.",
        "- Data is best-effort and may be delayed, stale or briefly unavailable; check a site's",
        "  own status before relying on it, and cache what you fetch.",
        "- Where a topic has a canonical site, prefer it: the newer site listed below is canonical.",
        "  Older primary sites stay live with a banner pointing to the canonical one.",
        "",
        "## MCP server (for agents)",
        "",
        "- Read-only MCP over all of these sites (buses, grocery prices, home prices",
        "  and deals, sky summary, parcels), no account needed, rate-limited:",
        "  POST https://mcp.ziondata.link/mcp (stateless Streamable HTTP, JSON-RPC).",
        "- Claude Code: claude mcp add --transport http ziondata https://mcp.ziondata.link/mcp",
        "- Every tool result carries its source URL and freshness; cite both.",
        "",
        "## Sites",
        "",
    ]
    lines.append(f"- ziondata.link — the hub in this repository (this page, /robots.txt, /sitemap.xml)")
    for site in cfg["sites"]:
        if site.get("private"):
            continue
        url = site.get("url")
        if not url:
            continue
        group = groups.get(site.get("group"), site.get("group", ""))
        note = " — planned, not yet live" if site.get("planned") else ""
        lines.append(f"- [{site.get('name', site['id'])}]({url}) — {group}{note}")
    lines.append("")
    lines.append("Canonical sites take precedence when two sites cover the same topic.")
    return "\n".join(lines).encode("utf-8")


def sitemap_xml() -> bytes:
    locs = [APEX + "/"]
    for site in load_config(False)["sites"]:
        url = site.get("url")
        if url and url not in locs:
            locs.append(url)
    body = [
        "<?xml version='1.0' encoding='UTF-8'?>",
        "<urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>",
    ]
    body.extend(f"<url><loc>{loc}</loc></url>" for loc in locs)
    body.append("</urlset>")
    return "\n".join(body).encode()


CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "ziondata-hub/1.0"
    sys_version = ""  # do not advertise the Python version in Server/error pages

    def send_error(self, code, message=None, explain=None) -> None:
        # Framework errors (malformed request, unsupported method) must not
        # bypass the security headers or leak a stack-flavoured HTML page.
        body = f"{code} {self.responses.get(code, ('error',))[0]}".encode()
        try:
            self._send(code, body, "text/plain; charset=utf-8")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send(
        self, code: int, body: bytes, ctype: str, cache: str = "no-store",
        etag: str | None = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if etag:
            self.send_header("ETag", etag)
        for name, value in security_headers():
            self.send_header(name, value)
        self.end_headers()
        if getattr(self, "command", "") != "HEAD":
            self.wfile.write(body)

    def _redirect_apex(self) -> None:
        # self.path includes the query string. The host is fixed, so this is not an open redirect.
        target = APEX + (self.path if self.path.startswith("/") else "/")
        body = b""
        self.send_response(301)
        self.send_header("Location", target)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "public, max-age=3600")
        for name, value in security_headers():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        host = (self.headers.get("Host") or "").split(":")[0].lower()
        if host == "www.ziondata.link":
            return self._redirect_apex()
        path = self.path.split("?", 1)[0]
        show_private = owner_authorized(self.path, self.headers)
        if path in ("/", "/index.html"):
            shell = ROOT / "index.html"
            stat = shell.stat()
            etag = f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'
            offered = {
                tag.strip().removeprefix("W/")
                for tag in self.headers.get("If-None-Match", "").split(",")
            }
            if etag in offered or "*" in offered:
                return self._send(304, b"", CONTENT_TYPES[".html"], SHELL_CACHE, etag)
            return self._send(
                200, shell.read_bytes(), CONTENT_TYPES[".html"], SHELL_CACHE, etag
            )
        if path == "/sites.json":
            body = json.dumps(load_config(show_private), ensure_ascii=False).encode("utf-8")
            return self._send(
                200,
                body,
                CONTENT_TYPES[".json"],
                "no-store" if show_private else "public, max-age=60",
            )
        if path == "/api/status":
            body = json.dumps(status(show_private), ensure_ascii=False).encode("utf-8")
            # Public snapshot may be shared briefly (it is already a shared
            # 30s server snapshot); the owner view is never cached anywhere.
            cache = "no-store" if show_private else "public, max-age=15, stale-while-revalidate=30"
            return self._send(200, body, CONTENT_TYPES[".json"], cache)
        if path == "/api/health":
            code, payload = health()
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return self._send(code, body, CONTENT_TYPES[".json"])
        if path == "/robots.txt":
            return self._send(200, robots_txt(), CONTENT_TYPES[".txt"], "public, max-age=3600")
        if path == "/llms.txt":
            return self._send(200, llms_txt(), CONTENT_TYPES[".txt"], "public, max-age=3600")
        if path == "/sitemap.xml":
            return self._send(200, sitemap_xml(), CONTENT_TYPES[".xml"], "public, max-age=3600")
        if path in ("/favicon.ico", "/favicon.png"):
            return self._send(200, FAVICON_PNG, CONTENT_TYPES[".png"], "public, max-age=86400")
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, fmt: str, *args) -> None:
        log.debug("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global PORT
    if "--port" in sys.argv:
        PORT = int(sys.argv[sys.argv.index("--port") + 1])
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("ziondata.link hub on http://%s:%d", HOST, PORT)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
