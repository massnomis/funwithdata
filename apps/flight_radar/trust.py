"""Trust strip, About text and shareable/saved views for Sky Radar.

Plain-text honesty: every statement names its source, age, coverage and limit.
Nothing here invents a number or a timestamp: with no data loaded yet it says so.
"""

from __future__ import annotations

import html
import json
import urllib.parse
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Jerusalem")
BASE_URL = "https://flights.ziondata.link/"
IAA_BOARD_URL = "https://data.gov.il/dataset/3dfc6b2a-bc1d-4770-8d5f-457ce50a73b3"
# One live tile is refreshed per ~160-170 s quota cycle, so a tile older than
# this is late, not broken: the same threshold as sky.adsb.STALE_TILE_S.
LIVE_STALE_S = 150
SNAPSHOT_STALE_MIN = 20
# A timestamp this far ahead of our clock is clock skew, not freshness:
# beyond it the age is unknown and must be flagged, never clamped to
# "just now" / "0 min old".
FUTURE_TOLERANCE_S = 120
DEFAULT_RADIUS_NM = 250
DEFAULT_VIEW_SLUG = "europe"
# What the page says before its JavaScript runs (site_polish shell): what Sky
# Radar shows, which layer is live and which is a snapshot, and the sources,
# in the same words the hero, coverage line and trust strip use after load.
SHELL_TEXT = (
    "Every Israeli airline flight in the air, over Israel and worldwide.\n\n"
    "Live positions come from adsb.lol, within 250 NM of the chosen centre, "
    "filled in tile by tile. The worldwide layer is the OpenSky Network "
    "snapshot, refreshed at most every 15 minutes, so those positions can be "
    "up to 15 minutes old and the plane has moved since. Routes come from "
    "adsbdb, and the Ben Gurion schedule from the Israel Airports Authority "
    "via data.gov.il. Nothing here is for navigation or emergencies.\n\n"
    "כל טיסות החברות הישראליות באוויר, מעל ישראל ובעולם. המיקומים החיים "
    "מגיעים מ־adsb.lol, והשכבה העולמית היא תמונת מצב של OpenSky Network "
    "שמתעדכנת לכל היותר כל 15 דקות, כך שהמיקומים בה עלולים להיות בני "
    "15 דקות. לא לניווט ולא לחירום."
)


BOARD_CAPTION = (
    "From 2 hours ago to 6 hours ahead, Israel time. Source: Israel Airports Authority, data.gov.il. "
    "Expected is the Authority's estimate and can still change. The table is re-read every five "
    "minutes; its own last-update time is UNKNOWN."
)


def eta_text(eta: float | None, snapshot: bool) -> str:
    """Time to land with its basis, or nothing. A snapshot position is already
    minutes old, so no time to land is worked out from it."""
    if snapshot or eta is None or eta != eta:  # eta != eta: NaN
        return ""
    return f"roughly {int(eta)} min to land (estimate: straight-line distance at current speed)"


def _world_dt(world_at: str | None) -> datetime | None:
    """The snapshot's ISO timestamp as an aware datetime, or None."""
    if not world_at:
        return None
    try:
        dt = datetime.fromisoformat(world_at)
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def trust_strip_html(
    now: datetime,
    live_at: float | None,
    world_at: str | None,
    show_world: bool,
    radius_nm: int,
    oldest_live_at: float | None = None,
) -> str:
    """The trust strip: Source / Updated (data as of) / Coverage / Caveat, or an honest
    'not loaded yet' / 'stale' sentence instead of a made-up freshness."""
    e = html.escape
    stale: list[str] = []

    if live_at:
        raw_age = int(now.timestamp() - float(live_at))
        age = max(0, raw_age)
        word = "just now" if age < 3 else f"{age} s old" if age < 120 else f"{age // 60} min old"
        when = datetime.fromtimestamp(float(live_at), TZ).strftime("%H:%M:%S")
        if raw_age < -FUTURE_TOLERANCE_S:
            as_of = [
                f"newest live tile is timestamped {when} Israel time, in the future, "
                "so its real age is unknown"
            ]
            stale.append("live positions are future-dated (a feed clock looks wrong)")
        else:
            as_of = [f"newest live tile updated {when} Israel time ({word})"]
        if (
            oldest_live_at
            and float(oldest_live_at) <= now.timestamp() + FUTURE_TOLERANCE_S
            and float(oldest_live_at) < float(live_at) - LIVE_STALE_S
        ):
            oldest_when = datetime.fromtimestamp(float(oldest_live_at), TZ).strftime("%H:%M:%S")
            oldest_age = max(0, int(now.timestamp() - float(oldest_live_at)))
            as_of.append(f"oldest live tile {oldest_when} ({oldest_age // 60} min old)")
            stale.append(f"some live tiles are older (oldest {oldest_when})")
        if age > LIVE_STALE_S:
            stale.append(f"live positions are {word}, older than {LIVE_STALE_S} s")
    else:
        as_of = ["live positions not loaded yet"]

    if show_world:
        dt = _world_dt(world_at)
        if dt is None:
            as_of.append("worldwide snapshot not loaded yet")
        elif (now - dt).total_seconds() < -FUTURE_TOLERANCE_S:
            as_of.append(
                f"worldwide snapshot is timestamped {dt.astimezone(TZ).strftime('%H:%M')} "
                "Israel time, in the future, so its real age is unknown"
            )
            stale.append("the worldwide snapshot is future-dated (a feed clock looks wrong)")
        else:
            minutes = max(0, int((now - dt).total_seconds() // 60))
            as_of.append(
                f"worldwide snapshot taken {dt.astimezone(TZ).strftime('%H:%M')} Israel time "
                f"({minutes} min old, refreshed at most every 15 min)"
            )
            if minutes > SNAPSHOT_STALE_MIN:
                stale.append(f"the worldwide snapshot is {minutes} min old")

    parts = [
        "<b>Source · <span lang='he' dir='rtl'>מקור</span>:</b> adsb.lol live positions; "
        "OpenSky Network worldwide snapshot; Israel Airports Authority via data.gov.il (schedule).",
        "<b>Updated / data as of · <span lang='he' dir='rtl'>עודכן / נכון ל</span>:</b> "
        + "; ".join(as_of) + ".",
        "<b>Coverage · <span lang='he' dir='rtl'>כיסוי</span>:</b> "
        f"live positions {int(radius_nm)} NM (about {int(radius_nm) * 2} km) around "
        "the chosen centre, filled in from the nearest live tiles first; the worldwide layer is every "
        "aircraft in the snapshot, whatever the distance.",
        "<b>Caveat · <span lang='he' dir='rtl'>הסתייגות</span>:</b> volunteer ADS-B receivers, so gaps are normal; snapshot positions are up to "
        "15 minutes old and the plane has moved since; counts are aircraft in view, not official "
        "movements; nothing here is for navigation or emergencies.",
    ]
    parts.append(
        "<b>Credit · <span lang='he' dir='rtl'>קרדיט</span>:</b> "
        "Contains information from <a href='https://adsb.lol'>adsb.lol</a>, which is made "
        "available here under the "
        "<a href='https://opendatacommons.org/licenses/odbl/1-0/'>Open Database License "
        "(ODbL)</a>. Worldwide snapshot: OpenSky Network; routes: adsbdb; schedule: Israel "
        "Airports Authority via data.gov.il. No licence is claimed here for those three."
    )
    if stale:
        parts.append(
            "<b>Stale · <span lang='he' dir='rtl'>לא עדכני</span>:</b> " + e("; ".join(stale)) + ". Treat what is shown as the last good copy, "
            "not as current."
        )
    return "<div class='fr-trust'>" + " ".join(parts) + "</div>"


def preset_url(
    find: str,
    view_slug: str,
    radius_nm: int,
    default_radius_nm: int = DEFAULT_RADIUS_NM,
    default_view_slug: str = DEFAULT_VIEW_SLUG,
) -> str:
    """The page address that reopens this exact view: the same query params the page
    already keeps in sync (find, view, radius). Defaults are left out of the URL."""
    params: dict[str, str] = {}
    query = (find or "").strip()
    if query:
        params["find"] = query
    if view_slug and view_slug != default_view_slug:
        params["view"] = view_slug
    if int(radius_nm) != int(default_radius_nm):
        params["radius"] = str(int(radius_nm))
    return BASE_URL + ("?" + urllib.parse.urlencode(params) if params else "")


def flight_url(callsign: str) -> str:
    """Permalink to one flight: ?flight=ELY001 reopens the page with that flight
    in the Find box, so its card, age and source are the first thing shown."""
    code = (callsign or "").strip()
    if not code:
        return BASE_URL
    return BASE_URL + "?" + urllib.parse.urlencode({"flight": code})


def degraded_line(now: datetime, quota_wait_s: float, show_world: bool,
                  world_at: str | None, paused: bool = False) -> str:
    """What the page says when the live feed returns nothing: why, what is still
    shown instead (with its age), and whether retrying happens on its own. The
    retry sentence is used only when the page really is retrying (its fragment
    runs every few seconds); with Pause updates on it says retry is paused."""
    if quota_wait_s and quota_wait_s > 0:
        why = ("Live feed paused — the live source is rate-limiting us, so no new "
               "live positions are being fetched")
        resume = f" Live fetching resumes in about {max(1, round(quota_wait_s))} s."
    else:
        why = "Live feed not responding — no new live positions are being fetched"
        resume = ""
    dt = _world_dt(world_at) if show_world else None
    if dt is not None:
        minutes = max(0, int((now - dt).total_seconds() // 60))
        shown = (f"Showing the worldwide snapshot taken "
                 f"{dt.astimezone(TZ).strftime('%H:%M')} Israel time ({minutes} min old) instead")
    elif show_world:
        shown = "The worldwide snapshot has not loaded either, so little or nothing is shown"
    else:
        shown = "The worldwide layer is off, so little or nothing is shown"
    tail = (
        "Automatic retry is paused while Pause updates is on; turn it off to retry."
        if paused
        else "This page retries automatically;"
    )
    return (f"{why}. {shown}.{resume} {tail} anything "
            "shown is the last good copy, not current. "
            "השידור החי מושהה; מה שמוצג הוא העותק האחרון, לא מיקום עדכני.")


def about_markdown(board_url: str = IAA_BOARD_URL) -> str:
    """About this data: source, vintage, unit, caveats, citation, and what it can't tell you."""
    return (
        "**Source** — Live positions: adsb.lol (volunteer ADS-B receivers). Worldwide snapshot: "
        "OpenSky Network, refreshed at most every 15 minutes. Routes: adsbdb. Schedule: Israel "
        f"Airports Authority flight table via [data.gov.il]({board_url}).\n\n"
        "**Vintage** — Live positions: updated every few seconds while the page is open, and the "
        "trust strip shows the age of the last update. Worldwide snapshot: taken at the time shown, "
        "up to 15 minutes old. Schedule: the published table; we re-read it every five minutes.\n\n"
        "**Unit** — Altitude in feet (ft), speed in knots (kt) with km/h, distance in nautical miles "
        "(NM; 1 NM ≈ 1.85 km). Numbers count aircraft in view now, not flights, passengers or official "
        "movements.\n\n"
        "**Caveats** — Coverage depends on volunteer receivers, so gaps are normal and aircraft "
        "without ADS-B are missing. A plane counts as Israeli by tail number (4X-), Israeli ICAO "
        "address or Israeli airline flight code (see 'What the numbers mean' in the list tabs). "
        "An ETA is estimated from distance and speed, not a timetable; it is a straight-line figure "
        "and is not shown for snapshot positions. A flight number can be reused, "
        "so a schedule match can be wrong.\n\n"
        "**Citation** — adsb.lol; OpenSky Network; adsbdb; Israel Airports Authority (data.gov.il). "
        "Credit the sources, not this page.\n\n"
        "**Attribution and terms** — Live positions: contains information from "
        "[adsb.lol](https://adsb.lol), which is made available here under the "
        "[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/) "
        "(adsb.lol's API docs and OpenAPI licence field state ODbL 1.0; checked 29 December 2026). "
        "Volunteer ADS-B receivers are credited through adsb.lol. The worldwide snapshot is shown "
        "with credit to the OpenSky Network; routes with credit to adsbdb. The adsbdb README "
        "states its flight-route data may not be copied, published or incorporated into other "
        "databases without permission, so routes are shown only as its lookup returns them. "
        "The Airports Authority table is published on data.gov.il under "
        "licence \"Other (Open)\". No licence is claimed here for the other feeds: reusing their "
        "data is under each source's own terms, so check with the source before reusing it.\n\n"
        "**What this can't tell you** — weather, terminal crowding or delay causes; official landing "
        "or passenger totals; any aircraft the receivers do not hear; and it is not for "
        "navigation, dispatch or emergency use; it is not for navigation."
    )


def presets_html(url: str) -> str:
    """A small browser-side widget: copy the shareable link to this view, or save it in this
    browser's localStorage (up to 8 views, nothing sent anywhere)."""
    return """<div style="font:13px system-ui;color:#aaa">
  <div style="color:#efefef;margin-bottom:6px">Shareable link to this view · <span dir="rtl" lang="he">קישור לתצוגה הזו</span></div>
  <div id="fr-link" style="color:#9c9c9c;word-break:break-all;margin-bottom:8px"></div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px">
    <button id="fr-copy" type="button">Copy link · העתקת קישור</button>
    <button id="fr-save" type="button">Save this view in this browser · שמירת התצוגה בדפדפן</button>
  </div>
  <div style="color:#efefef;margin:6px 0 4px">Saved views <span style="color:#8a8a8a">(this browser only)</span></div>
  <div id="fr-row" style="display:flex;flex-wrap:wrap;gap:6px"></div>
  <div id="fr-msg" role="status" aria-live="polite" style="color:#9c9c9c;margin-top:6px"></div>
</div>
<style>
#fr-copy,#fr-save{background:#191919;color:#efefef;border:1px solid #303030;border-radius:999px;
  padding:6px 12px;min-height:44px;font:inherit;font-size:12.5px;cursor:pointer}
#fr-copy:focus-visible,#fr-save:focus-visible{outline:3px solid #e6c36a;outline-offset:2px}
</style>
<script>
(() => {
  const URL0 = __URL__;
  const KEY = 'fr-presets-v1';
  const $ = (id) => document.getElementById(id);
  const list = () => { try { return JSON.parse(localStorage.getItem(KEY) || '[]').slice(0, 8); } catch (e) { return []; } };
  const msg = (t) => { $('fr-msg').textContent = t; };
  function draw() {
    const row = $('fr-row');
    row.textContent = '';
    const saved = list();
    if (!saved.length) { row.textContent = 'No saved views yet.'; return; }
    for (const p of saved) {
      const a = document.createElement('a');
      a.href = p.url; a.target = '_top'; a.textContent = p.name;
      a.style.cssText = 'color:#e6c36a;border:1px solid #303030;border-radius:999px;padding:4px 10px;text-decoration:none';
      row.appendChild(a);
    }
  }
  $('fr-link').textContent = URL0;
  $('fr-copy').onclick = async () => {
    try { await navigator.clipboard.writeText(URL0); msg('Link copied.'); }
    catch (e) { msg('Copy the link shown above.'); }
  };
  $('fr-save').onclick = () => {
    if (list().some((p) => p.url === URL0)) { msg('This view is already saved.'); return; }
    const name = prompt('Name this view');
    if (!name) return;
    try {
      localStorage.setItem(KEY, JSON.stringify([{name: name.slice(0, 40), url: URL0}, ...list()].slice(0, 8)));
      msg('Saved in this browser.'); draw();
    } catch (e) { msg('This browser did not allow saving.'); }
  };
  draw();
})();
</script>
""".replace("__URL__", json.dumps(url))
