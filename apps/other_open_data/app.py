"""other.ziondata.link — Israel open-data playground.

One tab per live open-data resource from the Israel-Open-Data-Resources index
(github.com/danielrosehill/Israel-Open-Data-Resources), plus an honest
catalogue of everything else in that index. Purpose: browse them side by
side, see each source and its licence, and mark Love it / Maybe / Skip to
keep a personal shortlist.

Rules baked in: live data only (never fake), every tab shows source +
licence + fetched-at, one dead source must not break the app, no scraping
of terms-prohibiting sites, no personal data, verdicts stay in session.
"""
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import provenance
import site_polish
import streamlit as st

UA = {"User-Agent": "ziondata-other/1.0 (open-data playground; https://other.ziondata.link)"}
HERE = Path(__file__).parent

st.set_page_config(page_title="Other — Israel open data playground",
                   page_icon="🧪", layout="wide",
                   initial_sidebar_state="collapsed")
# What the page says before its JavaScript runs (site_polish shell): what
# this playground is, the topics on offer, and how sources are credited,
# in the same words the Overview uses after load. No date, count or figure
# is hardcoded here: tabs date their data from the sources themselves.
SHELL_TEXT = (
    "A playground of live Israeli open-data resources that do not have "
    "their own ziondata.link site yet: the data.gov.il catalogue, the "
    "official Ben Gurion flight board, arnona rates, CBS price indices "
    "and series, Bank of Israel exchange rates, IMS weather forecasts, "
    "Knesset tables, the Open Budget, bus history and GTFS files, "
    "Pikud HaOref alerts, Tel Aviv GIS layers, municipal catalogues, "
    "planning and land sources, and a full catalogue of the rest.\n\n"
    "Each tab fetches its named official source live when you open it "
    "(cached briefly) and shows that source, its licence and "
    "when it was checked. A source that cannot be reached says so on "
    "its tab instead of showing a guess, and a live fetch here is not "
    "authoritative. Mark tabs Love it, Maybe or Skip to build a "
    "shortlist of what deserves its own site.\n\n"
    "Without JavaScript, read the plain summary at "
    "/app/static/nojs.html on this site; agents get a plain-text guide "
    "at /app/static/llms.txt."
)
site_polish.apply(
    site_polish.Preview(
        title="Other — Israel open data playground",
        description="Browse Israel's open-data resources side by side: live tables and maps "
        "with each source, its licence and when it was fetched.",
        url="https://other.ziondata.link",
        shell=SHELL_TEXT,
    )
)

# Phone-first shell (checked in iOS Simulator 2026-12-28): the 17-tab
# segmented control wrapped into 8 rows and pushed every tab's data below
# the fold, headings were poster-sized, and metric/filter columns stacked
# one per row. Keep the nav to one swipeable row, shrink headings, and
# let columns sit two-up on narrow screens.
st.markdown("""
<style>
.block-container {padding-top: 3.4rem; padding-left: 1rem; padding-right: 1rem;
                  max-width: 1100px;}
@media (max-width: 640px) {
  h1 {font-size: 1.55rem !important; line-height: 1.2 !important;}
  h2 {font-size: 1.3rem !important; line-height: 1.25 !important;}
  h3 {font-size: 1.1rem !important;}
  [data-testid="stButtonGroup"] > div,
  [data-testid="stButtonGroup"] [role="radiogroup"] {
    flex-wrap: nowrap !important; overflow-x: auto !important;
    -webkit-overflow-scrolling: touch; padding-bottom: 6px;
    /* Scroll hint: thin scrollbar plus a fade at the right edge, so it is
       clear the tab rail continues sideways on a phone. */
    scrollbar-width: thin;
    -webkit-mask-image: linear-gradient(to right, black calc(100% - 28px), transparent);
    mask-image: linear-gradient(to right, black calc(100% - 28px), transparent);}
  [data-testid="stButtonGroup"] button {
    flex: 0 0 auto !important; white-space: nowrap !important;
    min-height: 44px;}
  [data-testid="stHorizontalBlock"] {flex-wrap: wrap !important; gap: .5rem;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 42% !important; min-width: 42% !important;}
  [data-testid="stMetricValue"] {font-size: 1.35rem !important;}
  [data-testid="stRadio"] label {min-height: 40px;}
}
/* Accessibility: every tappable control is at least 44px tall, keyboard
   focus is always visible, and motion-sensitive visitors get no animation. */
button, [role="radio"], [role="tab"] {min-height: 44px;}
:focus-visible {outline: 3px solid currentColor !important; outline-offset: 2px;}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {animation: none !important; transition: none !important;
                          scroll-behavior: auto !important;}
}
/* Hebrew purpose line on the first screen: real RTL, right-aligned,
   language-tagged for screen readers (lang="he" dir="rtl" in markup). */
.he-purpose {direction: rtl; text-align: right; font-size: 1.05rem;
             line-height: 1.5; margin: .1rem 0 .6rem;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- helpers

def now_str():
    return datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%d %b %H:%M Israel time")


# Server-side fetches go only to the named public sources below, over
# https, with a size cap: a visitor-supplied value (search text, SQL,
# city key) is quoted into a fixed-host URL, and neither it nor an
# upstream redirect can turn this app into a fetcher for internal or
# arbitrary addresses, nor exhaust memory with an unbounded body.
ALLOWED_FETCH_HOSTS = frozenset({
    "ags.iplan.gov.il", "api.cbs.gov.il", "apis.cbs.gov.il",
    "arnona-israel.vercel.app", "boi.org.il", "data.gov.il",
    "edge.boi.gov.il", "gisn.tel-aviv.gov.il",
    "gtfs.mot.gov.il", "ims.gov.il", "jerusalem.datacity.org.il",
    "knesset.gov.il", "next.obudget.org",
    "open-bus-stride-api.hasadna.org.il", "www.odata.org.il",
    "www.oref.org.il",
})
MAX_FETCH_BYTES = 8 * 1024 * 1024
FETCH_TIMEOUT = 25  # seconds; a slow source must not hang a phone forever


def check_fetch_url(url):
    """Raise ValueError unless url is https on an allowlisted host."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_FETCH_HOSTS:
        raise ValueError(f"fetch refused (host not allowlisted): {parts.hostname!r}")
    if parts.username or parts.password:
        raise ValueError("fetch refused (credentials in URL)")
    return url


def _fetch_bytes(url):
    check_fetch_url(url)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as r:
        check_fetch_url(r.geturl())  # a redirect may not leave the allowlist
        body = r.read(MAX_FETCH_BYTES + 1)
    if len(body) > MAX_FETCH_BYTES:
        raise ValueError(f"response over {MAX_FETCH_BYTES} bytes; refusing")
    return body


@st.cache_data(ttl=provenance.CACHE_TTL_SECONDS, show_spinner="Fetching live data from the source…")
def fetch_json(url, ttl_note=""):
    return json.loads(_fetch_bytes(url).decode("utf-8-sig", "replace"))


@st.cache_data(ttl=provenance.CACHE_TTL_SECONDS, show_spinner="Fetching live data from the source…")
def fetch_text(url, encoding="utf-8"):
    return _fetch_bytes(url).decode(encoding, "replace")


def safe(fn, *args, **kwargs):
    """Run a fetch; return (data, error_str)."""
    try:
        return fn(*args, **kwargs), None
    except Exception as e:  # one dead source must not break the app
        return None, f"{type(e).__name__}: {e}"


def failure_message(name, err):
    """Plain words for a failed fetch: what happened, and that nothing
    stale or guessed is being shown in its place. Pure, so it is tested
    without Streamlit; the raw error stays available as a caption."""
    err = err or ""
    if "timed out" in err or err.startswith("TimeoutError"):
        what = "did not answer in time"
    elif err.startswith("HTTPError"):
        code = re.search(r"HTTP Error (\d+)", err)
        what = f"answered with an error (HTTP {code.group(1)})" if code \
            else "answered with an error"
    elif "response over" in err or "response larger than" in err:
        what = "returned far more data than this page will load"
    elif "fetch refused" in err:
        what = "sent this page somewhere it will not fetch from"
    elif err.startswith(("JSONDecodeError", "UnicodeDecodeError")):
        what = "returned data this page could not read"
    else:
        what = "could not be reached"
    return (f"{name} {what} right now, so this tab shows nothing rather "
            "than a guess or old figures. The other tabs still work.")


_err_counter = [0]


def source_error(name, err, extra=""):
    """The one failure surface for a dead source: plain message, the raw
    detail for anyone debugging, and a retry. Clicking reruns the tab;
    failed fetches are not cached, so the source is asked again."""
    st.error(failure_message(name, err) + (f" {extra}" if extra else ""))
    st.caption(f"Technical detail: {err}")
    _err_counter[0] += 1
    st.button("↻ Try again", key=f"retry-{_err_counter[0]}")


def trust_strip():
    """One-line trust summary; full provenance collapsed below it.

    The long form used to be a multi-line caption above every tab,
    pushing the data off a phone first screen. The summary keeps
    the Checked-is-fetch-time honesty visible; the rest is one tap
    away under "About the data", same order on every screen.
    """
    st.caption(
        "**Live official source** named on each tab · **Checked** is when "
        f"we fetched it ({provenance.cache_note()}), not the source’s publication date. "
        "Each tab also states the source’s own date, or that the source provides none.")
    about = st.expander(
        "About the data — source, checked time, coverage and caveats")
    about.markdown(
        "- **Source:** the official API named on each tab's own source line.\n"
        "- **Data as of:** the “Checked” time on that line is when we fetched it "
        f"(live fetch, {provenance.cache_note()}), not the source’s own publication date — "
        "look for the source’s own date beside the figures on the tab.\n"
        "- **Coverage:** 14 live-source tabs plus the full catalogue.\n"
        "- **Caveat:** a live fetch is not authoritative, and a source that cannot be "
        "reached says so instead of showing a guess.")


def source_line(source, licence, url, source_date=None):
    """Source + licence + fetch time + the source's own date on every tab.

    ``source_date`` is the date the payload itself carries (latest row
    update, sync time, forecast day…). When a payload carries none the
    line says so explicitly, so "Checked" is never read as data age.
    """
    st.caption(f"Source: [{source}]({url}) · Licence: {licence} · Checked {now_str()} "
               f"(our fetch time, {provenance.cache_note()} — not the source’s "
               f"publication date) · {provenance.source_date_label(source_date)}")


_dl_counter = [0]

# Licences that this app's own source line states clearly for reuse. Anything
# else (per-dataset, "confirm …", "no named licence", unofficial mirror,
# code-only MIT) gets no CSV: the tab shows an honest plain-text label instead.
CLEAR_LICENCE_FRAGMENTS = (
    "CC BY 4.0 data",
    "official statistics; credit CBS",
    "official; credit BOI",
    "official; credit the Knesset",
    "conspicuous IMS attribution",
    "other-open (data.gov.il terms",
    "your own session verdicts",
)


def licence_clear(licence):
    """True only when the licence text names terms that already allow reuse."""
    return any(f in (licence or "") for f in CLEAR_LICENCE_FRAGMENTS)


def csv_safe_value(value):
    """Neutralise spreadsheet formula injection in downloaded CSVs.

    Upstream text starting with =, +, - or @ (optionally after blanks)
    is a formula to Excel/Sheets; prefixing a quote keeps it text.
    Numbers pass through untouched.
    """
    if isinstance(value, str) and value.lstrip(" \t\r")[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def csv_safe(df):
    return df.map(csv_safe_value)


def download_csv(df, name, licence):
    if df is None or not len(df):
        return
    if not licence_clear(licence):
        st.caption(f"No CSV download — licence not clear: {licence}. "
                   "Use the source link on this tab and check its terms before reuse.")
        return
    _dl_counter[0] += 1
    st.download_button("⬇ Download CSV",
                       csv_safe(df).to_csv(index=False).encode("utf-8-sig"),
                       file_name=name, mime="text/csv", use_container_width=True,
                       key=f"dl-{name}-{_dl_counter[0]}")


VERDICT_OPTIONS = ["—", "❤️ Love it", "🤔 Maybe", "⏭ Skip"]


def _sync_verdict(tab_id, where):
    choice = st.session_state[f"verdict-{tab_id}-{where}"]
    st.session_state.setdefault("verdicts", {})[tab_id] = choice
    for other in ("top", "bottom"):
        if other != where:
            st.session_state[f"verdict-{tab_id}-{other}"] = choice


def verdict(tab_id, where="bottom"):
    # Shown at the top and bottom of each tab: on a phone the bottom copy
    # is many scrolls away, and marking verdicts is the point of the site.
    if where == "bottom":
        st.divider()
    current = st.session_state.setdefault("verdicts", {}).get(tab_id, "—")
    st.radio("Your mark — is this one useful to you?" if where == "bottom"
             else "Your mark:",
             VERDICT_OPTIONS, index=VERDICT_OPTIONS.index(current),
             horizontal=True, key=f"verdict-{tab_id}-{where}",
             on_change=_sync_verdict, args=(tab_id, where))


# tab_id -> (label, one-liner shown to visitors)
TABS = {
    "overview": ("🏠 Overview", "What this playground is"),
    "datagov": ("🗂 data.gov.il", "Search 1,200+ official datasets"),
    "flydata": ("✈️ Flight board", "Official Ben Gurion arrivals/departures"),
    "arnona": ("🏠 Arnona rates", "What is arnona per m² in your town? 259 authorities"),
    "cbs_prices": ("📈 CBS price indices", "CPI, housing index, building inputs"),
    "cbs_series": ("📊 CBS series", "CBS time-series catalogue"),
    "boi": ("💱 Bank of Israel", "Representative FX rates + SDMX series"),
    "weather": ("🌦 Weather (IMS)", "What's the forecast in your city? Pick it by name"),
    "knesset": ("🏛 Knesset", "Bills, MKs, committees, votes via OData"),
    "budget": ("💰 Open Budget", "Where the state money goes, SQL API"),
    "buses": ("🚌 Buses (Stride/GTFS)", "Historical reliability + national GTFS files"),
    "alerts": ("🚨 Alerts (Oref)", "Home Front Command alerts — safety-framed"),
    "tlv_gis": ("🗺 Tel Aviv GIS", "262 municipal map layers"),
    "municipal": ("🏙 Municipal CKANs", "Jerusalem + odata.org.il catalogues"),
    "planning": ("🧭 Planning & land", "GovMap, iplan XPLAN, land tenders — status"),
    "catalogue": ("📚 Full catalogue", "All ~144 indexed projects, honest status"),
    "verdicts": ("❤️ Verdicts", "Your Love/Maybe/Skip list + export"),
}

# Overview topic picker: every live tab exactly once, grouped so a
# phone visitor sees all topics without swiping the clipped tab rail.
OVERVIEW_GROUPS = (
    ("Money and prices", ("arnona", "cbs_prices", "cbs_series", "boi", "budget")),
    ("Transport and safety", ("flydata", "buses", "alerts")),
    ("Places and weather", ("weather", "tlv_gis", "municipal", "planning")),
    ("Government and catalogues", ("datagov", "knesset", "catalogue")),
)


def _go_to_tab(label):
    # Button callback: runs before the rerun, so setting the nav
    # widget state here is allowed and keeps session verdicts.
    st.session_state["nav"] = label

# ---------------------------------------------------------------- tabs

def tab_overview():
    st.title("🧪 Other — Israel open data")
    # Hebrew first, not an afterthought: the audience is Israeli, and the
    # first screen used to be English-only. One purpose line, real RTL.
    st.markdown(
        '<p class="he-purpose" lang="he" dir="rtl">'
        "נתונים פתוחים חיים מישראל — מזג אוויר בעיר שלכם, ארנונה ביישוב, "
        "טיסות, שערי מטבע ועוד, כל מקור עם המקור והרישיון שלו. בחרו נושא למטה."
        "</p>", unsafe_allow_html=True)
    st.markdown(
        "Unlike the dedicated ziondata.link sites (buses, supermarkets, property, "
        "sky), this playground shows live Israeli open-data resources that "
        "do not have their own site yet. Pick a topic below, then mark "
        "**❤️ Love it / 🤔 Maybe / ⏭ Skip**; your shortlist is in **Verdicts**.")
    st.subheader("Pick a topic")
    for group, tab_ids in OVERVIEW_GROUPS:
        st.markdown(f"**{group}**")
        cols = st.columns(2)
        for i, tab_id in enumerate(tab_ids):
            label, what = TABS[tab_id]
            cols[i % 2].button(label, key=f"overview-go-{tab_id}",
                               help=what, use_container_width=True,
                               on_click=_go_to_tab, args=(label,))
            cols[i % 2].caption(what)
    st.caption("Your marks live in your browser session only — export them from the Verdicts tab.")
    about = st.expander(
        "About the data — honest-data rules, sources, licences and caveats")
    about.markdown(
        "- **Honest-data rules:** nothing here is faked. Dead, token-gated or "
        "licence-unclear sources say so on their tab. No Yad2/Madlan scraping, no "
        "personal data, no bank scrapers — those entries are catalogue-only with "
        "reasons.\n"
        "- **Index:** every tab is a live resource from the "
        "[Israel-Open-Data-Resources](https://github.com/danielrosehill/Israel-Open-Data-Resources) "
        "index — a community list of pointers to public datasets. Each tab names "
        "its source and licence, and says plainly when a licence is unclear.\n"
        "- **Source:** each tab fetches its own named public source at view time — "
        "data.gov.il CKAN, the Airports Authority flight board, Arnona Israel, CBS, the "
        "Bank of Israel, IMS, the Knesset, Open Budget, Open Bus Stride, Pikud HaOref, "
        "Tel Aviv GIS, municipal CKANs and the planning sources named on their tabs.\n"
        f"- **Vintage:** live when you open the tab, {provenance.cache_note()}; the “Checked” time "
        "on the source line is our fetch time, not the source’s publication date — "
        "a source can publish rarely and still be fetched today. Where a source "
        "provides its own date, look for it beside the figures. No archive is kept here.\n"
        "- **Unit:** whatever the source publishes — rows, NIS/m²/yr for arnona, index "
        "points, NIS per currency unit, forecast °C, GTFS files. The unit is printed on "
        "the tab.\n"
        "- **Licences:** taken only from each tab's own source line, never assumed. The "
        "catalogue file (catalogue.json) has no licence field, so catalogue entries are "
        "link-outs — check the project's own repository before reuse.\n"
        "- **Caveats:** a live fetch is not authoritative. Dead, gated or licence-unclear "
        "sources say so on their tab; the alerts tab is an unofficial mirror and never "
        "the source of truth; provisional indices are labelled as such.\n"
        "- **Citation:** cite this playground and the source its tab names, e.g. "
        "“Other (other.ziondata.link), data from data.gov.il”.\n"
        "- **What this can't tell you:** whether a source is complete, current or "
        "correct, whether a licence covers bulk redistribution, or what a number means "
        "in the source's own methodology. Open the source.\n"
        "- **For agents:** plain-text guide at `/app/static/llms.txt`, no-JavaScript "
        "view at `/app/static/nojs.html`.")


def tab_datagov():
    st.header("🗂 data.gov.il catalogue")
    st.markdown("Israel's official open-data portal, live via its CKAN API. "
                "Search in Hebrew or English; every dataset shows its licence and last update.")
    presets = {"—": "", "Flights (flydata)": "flydata", "Fuel prices דלק": "דלק",
               "Earthquakes רעידות אדמה": "רעידות אדמה", "Boundaries גבולות": "גבולות",
               "Aircraft register כלי טיס": "כלי טיס", "Shelters מקלטים": "מקלטים",
               "Education חינוך": "חינוך", "Health בריאות": "בריאות"}
    c1, c2 = st.columns([1, 2])
    preset = c1.selectbox("Preset search", list(presets), key="dg-preset")
    q = c2.text_input("Search datasets", value=presets[preset], key="dg-q")
    url = ("https://data.gov.il/api/3/action/package_search?rows=25&q="
           + urllib.parse.quote(q))
    data, err = safe(fetch_json, url)
    latest = provenance.latest_in_records(
        (data or {}).get("result", {}).get("results", []), ["metadata_modified"])
    source_line("data.gov.il CKAN API", "per-dataset (check each row; `other-open` ≠ CC BY)",
                "https://data.gov.il",
                f"latest dataset update in these results {latest}" if latest else None)
    if err:
        source_error("data.gov.il", err)
        return
    res = data["result"]
    st.metric("Datasets matching", f"{res['count']:,}")
    rows = []
    for r in res["results"]:
        rows.append({
            "Title": r.get("title"), "Updated": (r.get("metadata_modified") or "")[:10],
            "Licence": r.get("license_id"), "Org": (r.get("organization") or {}).get("title"),
            "Resources": len(r.get("resources", [])),
            "Formats": ", ".join(sorted({x.get("format", "?") for x in r.get("resources", [])})),
            "Link": f"https://data.gov.il/dataset/{r.get('name')}",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True, height=340,
                 column_config={"Link": st.column_config.LinkColumn("Link", display_text="open ↗")})
    download_csv(df, "datagov-search.csv", "per-dataset (check each row; `other-open` ≠ CC BY)")
    st.caption("Titles here are as data.gov.il publishes them, mostly in Hebrew. "
               "Each row links to the dataset page, where its licence is stated.")


# Phone order: the time, flight and city first — airline/status used to
# push the times off the right edge of a phone screen.
FLY_FIELDS = {"CHSTOL": "Time", "CHPTOL": "Updated", "CHFLTN": "Flight",
              "CHLOC1D": "City", "CHRMINE": "Status", "CHOPERD": "Airline",
              "CHAORD": "A/D", "CHLOCCT": "Country", "CHTERM": "Terminal"}


def tab_flydata():
    st.header("✈️ Flight board — Ben Gurion")
    st.markdown("Official Ben Gurion arrivals/departures from data.gov.il, updated about every "
                "15 minutes. This could give Sky Radar an official board and reduce OpenSky dependence.")
    rid = "e83f763b-b7d7-479e-b172-ae981ddc6de5"
    direction = st.radio("Direction", ["Arrivals", "Departures", "Both"],
                         horizontal=True, key="fly-dir")
    q = st.text_input("Filter by city / airline / flight no.", key="fly-q")
    # Whole board (~2.4k rows): a 500-row slice showed yesterday/far-future
    # flights first. Direction filters server-side; nearest-first below.
    url = f"https://data.gov.il/api/3/action/datastore_search?resource_id={rid}&limit=3000"
    if direction != "Both":
        code = "A" if direction == "Arrivals" else "D"
        url += "&filters=" + urllib.parse.quote(json.dumps({"CHAORD": code}))
    if q:
        url += "&q=" + urllib.parse.quote(q)
    data, err = safe(fetch_json, url)
    latest = provenance.latest_in_records(
        (data or {}).get("result", {}).get("records", []), ["CHPTOL"])
    source_line("Israel Airports Authority via data.gov.il", "other-open (data.gov.il terms; credit required)",
                "https://data.gov.il/dataset/flydata",
                f"latest board update {latest}" if latest else None)
    if err:
        source_error("The flight board (flydata)", err)
        return
    recs = data["result"]["records"]
    df = pd.DataFrame(recs)
    if len(df):
        if direction != "Both":
            df = df[df["CHAORD"] == ("A" if direction == "Arrivals" else "D")]
        df = df.rename(columns=FLY_FIELDS)
        keep = [c for c in FLY_FIELDS.values() if c in df.columns]
        df = df[keep]
        # Nearest flights first: raw CKAN order starts with yesterday.
        parsed_time = pd.to_datetime(df["Time"], errors="coerce")
        now = pd.Timestamp.now(tz="Asia/Jerusalem").tz_localize(None)
        df = df.assign(_near=(parsed_time - now).abs()).sort_values("_near").drop(columns="_near")
        # Raw ISO timestamps eat the whole phone width; show day + time.
        for col in ("Time", "Updated"):
            if col in df.columns:
                parsed = pd.to_datetime(df[col], errors="coerce")
                df[col] = parsed.dt.strftime("%d %b %H:%M").where(parsed.notna(), df[col])
        st.metric("Flights shown", len(df))
        st.dataframe(df, use_container_width=True, hide_index=True, height=340)
        download_csv(df, "flydata.csv", "other-open (data.gov.il terms; credit required)")
    else:
        st.warning("No flights returned for that filter.")


def tab_arnona():
    st.header("🏠 Arnona — property tax rates")
    st.markdown("Every authority's arnona tariff in NIS per m² per year, by use and zone. "
                "“Arnona is about X NIS/m² here” belongs on every Nadlan2 / Mapping Aliyah town page "
                "— and in Golan research.")
    meta, err = safe(fetch_json, "https://arnona-israel.vercel.app/api/v1/meta")
    synced = provenance.latest_date([(meta or {}).get("synced_at")])
    source_line("Arnona Israel (community dataset from official municipal orders)",
                "CC BY 4.0 data · MIT code", "https://github.com/mikey641/arnona-israel",
                f"dataset synced {synced}" if synced else None)
    if err:
        source_error("The Arnona API", err)
        return
    c = st.columns(4)
    c[0].metric("Authorities", meta["authorities"])
    c[1].metric("With rates", meta["authorities_with_rates"])
    c[2].metric("Tariffs", f"{meta['tariffs']:,}")
    c[3].metric("Synced", meta["synced_at"][:10])
    cats = [x["key"] for x in meta["categories"]]
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Category", cats, key="arn-cat")
    year = c2.selectbox("Year", sorted(meta["years"], reverse=True), key="arn-year")
    city = c3.text_input("City key (e.g. tel-aviv, katsrin — blank = all)", key="arn-city")
    url = (f"https://arnona-israel.vercel.app/api/v1/tariffs?category={category}"
           f"&year={year}&limit=500")
    if city.strip():
        url += "&city=" + urllib.parse.quote(city.strip())
    data, err = safe(fetch_json, url)
    if err:
        source_error("The arnona tariffs", err)
        return
    df = pd.DataFrame(data["tariffs"])
    st.caption(f"{data['total']:,} tariffs match · unit: {data['unit']} · "
               "rates are informational, personal discounts not included")
    if len(df):
        show = [x for x in ["city_name", "rate_per_sqm", "category_label", "zone",
                            "code", "size_from", "size_to", "city_key", "confidence",
                            "needs_review", "source_url"] if x in df.columns]
        display = df[show].rename(columns={
            "city_name": "Authority", "rate_per_sqm": "NIS/m²/yr",
            "category_label": "Category", "zone": "Zone", "code": "Code",
            "size_from": "Size from", "size_to": "Size to", "city_key": "City key",
            "confidence": "Confidence", "needs_review": "Needs review"})
        st.dataframe(display, use_container_width=True, hide_index=True, height=340,
                     column_config={"source_url": st.column_config.LinkColumn(
                         "Official order", display_text="PDF ↗")})
        if "rate_per_sqm" in df and df["city_key"].nunique() > 3:
            med = (df.groupby("city_name")["rate_per_sqm"].median()
                   .sort_values(ascending=False).head(20))
            st.subheader("Median rate by authority (top 20 in this slice)")
            st.bar_chart(med)
        download_csv(df, "arnona-tariffs.csv", "CC BY 4.0 data · MIT code")


def tab_cbs_prices():
    st.header("📈 CBS price indices")
    st.markdown("Central Bureau of Statistics indices: CPI, housing prices, building-input costs. "
                "An index compares prices with a base period — it is not itself a price in shekels.")
    catalog, err = safe(fetch_json, "https://api.cbs.gov.il/Index/Catalog/Catalog?lang=en")
    if err:
        source_line("CBS Index API", "official statistics; credit CBS", "https://api.cbs.gov.il")
        source_error("The CBS index catalogue", err)
        return
    chapters = [ch for ch in catalog["chapters"] if ch.get("mainCode")]
    labels = {f"{ch['chapterName']} ({ch['mainCode']})": ch["mainCode"] for ch in chapters}
    pick = st.selectbox("Index", list(labels), key="cbs-idx")
    months = st.slider("Months of history", 6, 120, 36, key="cbs-months")
    code = labels[pick]
    data, err = safe(fetch_json,
                     f"https://api.cbs.gov.il/index/data/price?id={code}"
                     f"&format=json&download=false&last={months}")
    if err:
        source_line("CBS Index API", "official statistics; credit CBS", "https://api.cbs.gov.il")
        source_error("The CBS index data", err)
        return
    months_seen = [f"{d['year']}-{d['month']:02d}" for m in data.get("month", [])
                   for d in m.get("date", []) if d.get("year") and d.get("month")]
    latest = max(months_seen) if months_seen else None
    source_line("CBS Index API", "official statistics; credit CBS", "https://api.cbs.gov.il",
                f"latest index month {latest}" if latest else None)
    rows = []
    for m in data.get("month", []):
        for d in m.get("date", []):
            rows.append({"date": f"{d['year']}-{d['month']:02d}",
                         "value": (d.get("currBase") or {}).get("value"),
                         "monthly %": d.get("percent"), "yearly %": d.get("percentYear")})
    df = pd.DataFrame(rows).sort_values("date")
    if len(df):
        last = df.iloc[-1]
        c = st.columns(3)
        c[0].metric("Latest", f"{last['value']}", last["date"])
        c[1].metric("Monthly change", f"{last['monthly %']}%")
        c[2].metric("Yearly change", f"{last['yearly %']}%")
        st.line_chart(df.set_index("date")["value"])
        st.dataframe(df.tail(24), use_container_width=True, hide_index=True, height=340)
        download_csv(df, f"cbs-index-{code}.csv", "official statistics; credit CBS")
    st.caption("⚠️ Housing indices are provisional and revised — label them as such wherever they land.")


def tab_cbs_series():
    st.header("📊 CBS time-series catalogue")
    st.markdown("The CBS series API catalogue: population, trade, energy, environment and more. "
                "Mapping Aliyah already uses CBS town data; this is the deeper bench.")
    data, err = safe(fetch_json,
                     "https://apis.cbs.gov.il/series/catalog/level?id=1&format=json&download=false")
    source_line("CBS Series API", "official statistics; credit CBS", "https://apis.cbs.gov.il")
    if err:
        source_error("The CBS series catalogue", err)
        return
    cats = data.get("catalogs", {}).get("catalog", [])
    df = pd.DataFrame([{"Catalogue": c.get("name"), "Path": "/".join(map(str, c.get("path", [])))}
                       for c in cats])
    st.metric("Top-level catalogues", len(df))
    st.dataframe(df, use_container_width=True, hide_index=True, height=340)
    download_csv(df, "cbs-series-catalogue.csv", "official statistics; credit CBS")
    st.caption("This is the catalogue of available series. Open a series on the CBS site "
               "for its definition, base period and revision notes.")


def tab_boi():
    st.header("💱 Bank of Israel FX")
    st.markdown("Representative FX rates (daily) plus the SDMX statistics database. "
                "Rates are the Bank of Israel's daily representative rates, not a bank's buy/sell price.")
    data, err = safe(fetch_json, "https://boi.org.il/PublicApi/GetExchangeRates")
    latest = provenance.latest_in_records((data or {}).get("exchangeRates", []),
                                          ["lastUpdate"])
    source_line("Bank of Israel Public API", "official; credit BOI", "https://boi.org.il",
                f"latest rate update {latest}" if latest else None)
    if err:
        source_error("The Bank of Israel API", err)
        return
    df = pd.DataFrame(data["exchangeRates"])
    df["change %"] = (df["currentChange"] * 100).round(3)
    df = df.rename(columns={"key": "Currency", "currentExchangeRate": "NIS per unit",
                            "lastUpdate": "Updated"})
    st.dataframe(df[["Currency", "NIS per unit", "change %", "unit", "Updated"]],
                 use_container_width=True, hide_index=True, height=340)
    amount = st.number_input("Convert NIS amount to USD / EUR / GBP", value=1000000, step=10000,
                             key="boi-amt")
    rates = {r["Currency"]: r["NIS per unit"] for _, r in df.iterrows()}
    c = st.columns(3)
    for col, cur in zip(c, ["USD", "EUR", "GBP"]):
        if cur in rates:
            col.metric(cur, f"{amount / rates[cur]:,.0f}")
    download_csv(df, "boi-fx.csv", "official; credit BOI")
    st.subheader("SDMX series (example: USD/ILS daily, December 2026)")
    csv_text, err = safe(fetch_text,
                         "https://edge.boi.gov.il/FusionEdgeServer/sdmx/v2/data/dataflow/"
                         "BOI.STATISTICS/EXR/1.0/RER_USD_ILS?startperiod=2026-12-01&format=csv")
    if err:
        source_error("The Bank of Israel SDMX example", err)
    else:
        sdf = pd.read_csv(io.StringIO(csv_text))
        st.line_chart(sdf.set_index("TIME_PERIOD")["OBS_VALUE"])
        st.caption("The full Bank of Israel statistics database (interest, housing, credit…) "
                   "sits behind this same SDMX endpoint.")


def tab_weather():
    st.header("🌦 Weather — IMS forecasts")
    st.markdown("Official city forecasts from the Israel Meteorological Service "
                "(no token needed for this XML feed).")
    xml_text, err = safe(fetch_text,
                         "https://ims.gov.il/sites/default/files/ims_data/xml_files/isr_cities.xml",
                         encoding="iso-8859-8")
    if err:
        source_line("Israel Meteorological Service", "reuse with conspicuous IMS attribution + disclaimer",
                    "https://ims.gov.il")
        source_error("The IMS weather feed", err)
        return
    root = ET.fromstring(xml_text)
    rows = []
    for loc in root.iter("Location"):
        meta = loc.find("LocationMetaData")
        if meta is None:
            continue
        name = meta.findtext("LocationNameEng")
        heb = meta.findtext("LocationNameHeb")
        lat, lon = meta.findtext("DisplayLat"), meta.findtext("DisplayLon")
        for tu in loc.iter("TimeUnitData"):
            row = {"City": name, "עיר": heb, "Date": tu.findtext("Date"),
                   "lat": float(lat) if lat else None, "lon": float(lon) if lon else None}
            for el in tu.iter("Element"):
                row[el.findtext("ElementName")] = el.findtext("ElementValue")
            rows.append(row)
    df = pd.DataFrame(rows)
    if not len(df):
        source_line("Israel Meteorological Service", "reuse with conspicuous IMS attribution + disclaimer",
                    "https://ims.gov.il")
        st.warning("IMS feed parsed but contained no city forecasts.")
        return
    dates = sorted(df["Date"].dropna().unique())
    source_line("Israel Meteorological Service", "reuse with conspicuous IMS attribution + disclaimer",
                "https://ims.gov.il",
                (f"forecast days {dates[0]} to {dates[-1]} "
                 "(the feed gives forecast days, not an issue time)") if len(dates) else None)
    day = st.selectbox("Forecast day", dates, key="ims-day")
    day_df = df[df["Date"] == day].copy()
    for col in ["Maximum temperature", "Minimum temperature"]:
        if col in day_df:
            day_df[col] = pd.to_numeric(day_df[col], errors="coerce")
    # Named-place answer first: pick your city (English or Hebrew name)
    # and read its forecast, instead of hunting pins on the map or rows
    # in the table below. Same fetched data — no extra source call.
    cities = sorted(day_df["City"].dropna().unique())
    if cities:
        default = cities.index("Jerusalem") if "Jerusalem" in cities else 0
        city = st.selectbox("Your city / העיר שלכם", cities, index=default,
                            key="ims-city")
        row = day_df[day_df["City"] == city].iloc[0]
        heb = row.get("עיר") or ""
        st.subheader(f"{city}" + (f" · {heb}" if heb else "") + f" — {day}")
        c = st.columns(2)
        for i, label in enumerate(["Maximum temperature", "Minimum temperature"]):
            value = row.get(label)
            c[i].metric(
                "Max °C" if label.startswith("Maximum") else "Min °C",
                f"{value:.0f}°C" if pd.notna(value) else "not provided")
        st.caption("Forecast for the day above, from the IMS feed named on the "
                   "source line. The map and full table for every city follow.")
    st.map(day_df.dropna(subset=["lat", "lon"]), latitude="lat", longitude="lon",
           size=6000, height=340)
    show = [c for c in ["City", "Maximum temperature", "Minimum temperature", "עיר",
                        "Maximum relative humidity", "Minimum relative humidity",
                        "Wind direction and speed", "Weather code"] if c in day_df.columns]
    display = day_df[show].sort_values("City").rename(columns={
        "Maximum temperature": "Max °C", "Minimum temperature": "Min °C",
        "Maximum relative humidity": "Max humidity %",
        "Minimum relative humidity": "Min humidity %",
        "Wind direction and speed": "Wind"})
    st.dataframe(display, use_container_width=True, hide_index=True, height=340)
    download_csv(day_df, f"ims-forecast-{day}.csv", "reuse with conspicuous IMS attribution + disclaimer")
    st.caption("Station observations (10-minute Envista API) need an IMS token — that's a Samuel "
               "sign-up step; air-quality Envista likewise. Both are catalogue entries until then.")


KNESSET_SETS = ["KNS_Person", "KNS_Bill", "KNS_Committee", "KNS_Faction",
                "KNS_PlenumSession", "KNS_Query", "KNS_IsraelLaw", "KNS_KnessetDates"]


def tab_knesset():
    st.header("🏛 Knesset — OData API")
    st.markdown("Official Knesset data: MKs, bills, committees, plenary sessions, laws. "
                "Low fit to current sites, but a ready-made civic vertical for the hub if you love it.")
    entity = st.selectbox("Table", KNESSET_SETS, key="kn-set")
    top = st.slider("Rows", 5, 100, 25, key="kn-top")
    url = (f"https://knesset.gov.il/OdataV4/ParliamentInfo/{entity}"
           f"?$top={top}&$format=json&$orderby=Id%20desc")
    data, err = safe(fetch_json, url)
    latest = provenance.latest_in_records(
        (data or {}).get("value", []),
        ["LastUpdatedDate", "LastUpdateDate", "UpdatedDate", "ModifiedDate"])
    source_line("Knesset OData v4 API", "official; credit the Knesset", "https://knesset.gov.il",
                f"latest row update {latest}" if latest else None)
    if err:
        source_error("The Knesset API", err)
        return
    df = pd.DataFrame(data.get("value", []))
    st.metric("Rows", len(df))
    if len(df):
        st.dataframe(df, use_container_width=True, hide_index=True, height=340)
        download_csv(df, f"knesset-{entity}.csv", "official; credit the Knesset")
    st.caption("51 tables exist in total (votes, lobbyists, documents…). Hasadna's Open Knesset "
               "pipelines and the Knesset MCP wrap the same source.")


BUDGET_PRESETS = {
    "Biggest budget lines 2026": (
        "select year, code, title, net_allocated, net_executed from budget "
        "where year=2026 and depth=1 order by net_allocated desc limit 25"),
    "Education ministry over time": (
        "select year, net_allocated, net_executed from budget "
        "where code='0020' and depth=1 order by year"),
    "Defence vs education vs health": (
        "select year, title, net_allocated from budget where depth=1 "
        "and code in ('0015','0020','0024') and year>=2015 order by year, code"),
}


def tab_budget():
    st.header("💰 Open Budget — where the money goes")
    st.markdown("Hasadna's BudgetKey: state budget, procurement and supports since 1997, "
                "queryable with SQL. A possible hub vertical — confirm data licence before bulk reuse.")
    preset = st.selectbox("Preset query", list(BUDGET_PRESETS), key="bud-preset")
    query = st.text_area("SQL (read-only, budget table)", BUDGET_PRESETS[preset],
                         height=90, key="bud-sql")
    if st.button("Run query", key="bud-run"):
        st.session_state["bud-query"] = query
    query = st.session_state.get("bud-query", BUDGET_PRESETS[preset])
    url = "https://next.obudget.org/api/query?query=" + urllib.parse.quote(query)
    data, err = safe(fetch_json, url)
    years = [r.get("year") for r in (data or {}).get("rows", [])
             if isinstance(r, dict) and isinstance(r.get("year"), int)]
    source_line("Open Budget (Hasadna BudgetKey)", "confirm data licence with Hasadna before republication",
                "https://next.obudget.org",
                f"latest budget year in these rows {max(years)}" if years else None)
    if err:
        source_error("Open Budget", err)
        return
    df = pd.DataFrame(data.get("rows", []))
    if len(df):
        st.dataframe(df, use_container_width=True, hide_index=True, height=340)
        if "net_allocated" in df and "title" in df and df["title"].nunique() > 1 \
                and ("year" not in df or df["year"].nunique() == 1):
            st.bar_chart(df.set_index("title")["net_allocated"].head(15))
        download_csv(df, "open-budget.csv", "confirm data licence with Hasadna before republication")
    else:
        st.warning("Query returned no rows.")


def tab_buses():
    st.header("🚌 Buses — Stride + GTFS")
    st.markdown("Hasadna's Stride archive: historical SIRI + GTFS with a REST API — "
                "“this route is usually late at 08:00” reliability history for Bus2. "
                "Plus the Ministry of Transport's official GTFS files.")
    c1, c2 = st.columns(2)
    endpoint = c1.selectbox("Stride endpoint",
                            ["gtfs_agencies/list", "siri_stops/list", "gtfs_routes/list",
                             "rides_execution/list"], key="stride-ep")
    limit = c2.slider("Rows", 5, 100, 20, key="stride-limit")
    url = f"https://open-bus-stride-api.hasadna.org.il/{endpoint}?limit={limit}"
    data, err = safe(fetch_json, url)
    records = data if isinstance(data, list) else (data or {}).get("data", [])
    latest = provenance.latest_in_records(
        records, ["date", "created_at", "updated_at", "siri_ride__scheduled_start_time"])
    source_line("Open Bus Stride API (Hasadna)", "MIT code; data licence unstated — NGO-run",
                "https://open-bus-stride-api.hasadna.org.il/docs",
                f"latest record date {latest}" if latest else None)
    if err:
        source_error("The Stride bus API", err)
    else:
        df = pd.DataFrame(data if isinstance(data, list) else data.get("data", []))
        st.metric("Rows", len(df))
        if len(df):
            st.dataframe(df, use_container_width=True, hide_index=True, height=340)
            download_csv(df, "stride.csv", "MIT code; NGO-run — data licence unstated")
    st.subheader("Ministry of Transport GTFS files (live listing)")
    source_line("Ministry of Transport GTFS listing",
                "no licence stated on the listing — check MOT terms before reuse",
                "https://gtfs.mot.gov.il/gtfsfiles/")
    html, err = safe(fetch_text, "https://gtfs.mot.gov.il/gtfsfiles/")
    if err:
        source_error("The Ministry of Transport GTFS listing", err)
    else:
        files = re.findall(r'HREF="(/gtfsfiles/[^"]+)"', html)
        fdf = pd.DataFrame([{"File": f.split("/")[-1],
                             "URL": "https://gtfs.mot.gov.il" + f} for f in files])
        st.dataframe(fdf, use_container_width=True, hide_index=True, height=340,
                     column_config={"URL": st.column_config.LinkColumn("URL", display_text="download ↗")})
    st.caption("Real-time SIRI arrivals need Ministry registration — Bus2 already has its live feed; "
               "Stride's value is history, not live positions.")


def tab_alerts():
    st.header("🚨 Alerts — Pikud HaOref")
    st.warning("Safety framing: this is an unofficial mirror of the official alert JSON, "
               "shown for evaluation only. Never treat it as authoritative — the official "
               "Pikud HaOref app is the source of truth.")
    raw, err = safe(fetch_text,
                    "https://www.oref.org.il/WarningMessages/alert/alerts.json",
                    encoding="utf-8-sig")
    data = None
    if raw is not None and raw.strip():
        try:
            data = json.loads(raw)
        except Exception as e:
            err = f"unparseable alerts payload: {e}"
    source_line("Pikud HaOref alerts.json (unofficial)", "official data, unofficial endpoint; geo-blocked to Israeli IPs",
                "https://www.oref.org.il")
    if err:
        st.error(f"Live alerts endpoint not reachable from this server right now — {err}. "
                 "It is geo-blocked and intermittently refuses requests. "
                 "Use the official Pikud HaOref app for alerts.")
    elif data:
        st.json(data)
    else:
        st.success("✅ Endpoint reachable — no active alert payload right now "
                   "(empty response is Oref's 'all quiet' signal).")
    st.markdown(
        "**History, not live:** community datasets of past alerts are in the "
        "Catalogue tab (Public Safety & Civil Defence). They describe what "
        "happened, not what to do now — for current instructions, follow "
        "Pikud HaOref.")


def tab_tlv_gis():
    st.header("🗺 Tel Aviv GIS — 262 municipal layers")
    st.markdown("Tel Aviv-Yafo's ArcGIS MapServer: buildings, parcels, zoning, services. "
                "One city only, but the precision could pin BasketMap stores / Bus2 stops in TLV.")
    data, err = safe(fetch_json,
                     "https://gisn.tel-aviv.gov.il/arcgis/rest/services/IView2/MapServer?f=json")
    source_line("Tel Aviv-Yafo GIS (ArcGIS REST)", "no named bulk licence found — showcase use only until checked",
                "https://gisn.tel-aviv.gov.il")
    if err:
        source_error("Tel Aviv GIS", err)
        return
    layers = data.get("layers", [])
    df = pd.DataFrame([{"id": l["id"], "Layer (Hebrew)": l["name"],
                        "Type": l.get("type")} for l in layers])
    q = st.text_input("Filter layers (Hebrew substring)", key="tlv-q")
    if q:
        df = df[df["Layer (Hebrew)"].str.contains(q, na=False, regex=False)]
    st.metric("Layers", len(df))
    st.dataframe(df, use_container_width=True, hide_index=True, height=340)
    download_csv(df, "tlv-gis-layers.csv", "no named bulk licence found — showcase use only until checked")
    st.caption("The managed Tel Aviv open-data API needs a developer key; this ArcGIS service is "
               "the open door. Querying a layer returns GeoJSON features — try it in core, not the browser.")


def ckan_tab(base, title, licence, home_url):
    st.subheader(title)
    data, err = safe(fetch_json, f"{base}/api/3/action/package_search?rows=25")
    latest = provenance.latest_in_records(
        (data or {}).get("result", {}).get("results", []), ["metadata_modified"])
    source_line(title, licence, home_url,
                f"latest dataset update in these results {latest}" if latest else None)
    if err:
        source_error(title, err)
        return
    res = data["result"]
    st.metric("Datasets", f"{res['count']:,}")
    rows = [{"Title": r.get("title"), "Updated": (r.get("metadata_modified") or "")[:10],
             "Resources": len(r.get("resources", [])),
             "Link": f"{base}/dataset/{r.get('name')}"} for r in res["results"]]
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True, height=340,
                 column_config={"Link": st.column_config.LinkColumn("Link", display_text="open ↗")})
    download_csv(df, "ckan.csv", licence)


def tab_municipal():
    st.header("🏙 Municipal CKANs")
    st.markdown("Same CKAN shape as data.gov.il, smaller catalogues. "
                "Haifa's catalogue did not answer when last checked — see below.")
    ckan_tab("https://jerusalem.datacity.org.il", "Jerusalem DataCity (Hasadna)",
             "per-dataset", "https://jerusalem.datacity.org.il")
    ckan_tab("https://www.odata.org.il", "Midaat LaAm / odata.org.il (FOI + NGO data)",
             "per-dataset", "https://www.odata.org.il")
    st.subheader("Haifa Open Data")
    st.warning("opendata.haifa.muni.il did not answer when checked on 2026-12-28, "
               "so Haifa is catalogue-only here for now. Tel Aviv's managed API needs a "
               "developer key (see the Tel Aviv GIS tab for the open ArcGIS route).")


def tab_planning():
    st.header("🧭 Planning & land")
    st.markdown("Three official planning sources — addresses, parcels, "
                "“what's planned near here”, and land tenders — each with a caveat "
                "about what it can and cannot be used for today.")
    st.subheader("iplan ArcGIS (Planning Administration)")
    data, err = safe(fetch_json,
                     "https://ags.iplan.gov.il/arcgisiplan/rest/services?f=json")
    source_line("iplan ArcGIS REST", "reported CC BY downstream; confirm licence field",
                "https://ags.iplan.gov.il")
    if err:
        source_error("iplan", err,
                     extra="Treat its status as unverified. Plans filed online "
                     "from 2011 only; a filed plan is not an approval.")
    else:
        services = data.get("services", [])
        df = pd.DataFrame([{"Service": s.get("name"), "Type": s.get("type")} for s in services])
        st.metric("Services", len(df))
        st.dataframe(df, use_container_width=True, hide_index=True, height=340)
    st.subheader("GovMap")
    st.markdown("National map portal: address search, parcel/gush-helka, boundaries. "
                "Its official search needs a domain-bound token, and its licence does "
                "not clearly allow bulk redistribution of derived polygons, so this "
                "tab links out rather than republishing. "
                "Docs: https://api.govmap.gov.il/docs/intro")
    st.subheader("ILA Michrazim (land tenders)")
    st.markdown("Land Authority tender search lives at apps.land.gov.il/MichrazimSite. "
                "It has no documented public API, so this tab does not mirror it — "
                "open the official site for open tenders, deadlines and booklets.")
    st.subheader("Also in this family")
    st.markdown("- **Noga ISO** electricity consumption downloads — live page, disclaimer-heavy.\n"
                "- **TASE Data Hub** — stock-exchange API, key required, some free endpoints.\n"
                "- **Ministry of Health dashboard** — dashboard-only, corona-era; stale-data risk.\n"
                "- **Reshumot** — official gazette, publications not data.")


def tab_catalogue():
    st.header("📚 Full catalogue")
    st.markdown("All ~144 projects from Israel-Open-Data-Resources, by category. "
                "Live-tab resources are above; the rest are link-outs with honest reasons. "
                "The list itself has **no licence** — it's a discovery index, not something to republish wholesale.")
    source_line("Israel-Open-Data-Resources index (local catalogue.json)",
                "no licence field — link-outs only; check each project before reuse",
                "https://github.com/danielrosehill/Israel-Open-Data-Resources")
    try:
        rows = json.loads((HERE / "catalogue.json").read_text(encoding="utf-8"))
    except Exception:
        rows = []
    df = pd.DataFrame(rows)
    if not len(df):
        st.warning("catalogue.json missing next to app.py")
        return
    cats = ["All"] + sorted(df["category"].unique())
    cat = st.selectbox("Category", cats, key="cat-cat")
    q = st.text_input("Search name/description", key="cat-q")
    if cat != "All":
        df = df[df["category"] == cat]
    if q:
        df = df[df["name"].str.contains(q, case=False, na=False, regex=False)
                | df["description"].str.contains(q, case=False, na=False, regex=False)]
    st.metric("Entries", len(df))
    st.dataframe(df.rename(columns={"category": "Category", "name": "Project",
                                    "description": "Description", "url": "Link"}),
                 use_container_width=True, hide_index=True, height=340,
                 column_config={"Link": st.column_config.LinkColumn("Link", display_text="open ↗")})
    download_csv(df, "catalogue.csv", "catalogue.json has no licence field — link-outs only")
    st.markdown(
        "**Avoid / gated, plainly:** Yad2/Madlan scrapers (bulk collection needs verified written "
        "permission) · bank/personal-finance scrapers (credentials + personal data) · doctor/health "
        "personal datasets · dead Dira BeHanaha tracker (404) · unlicensed municipality polygons as a "
        "published source (2016 vintage) · code whose licence does not allow reuse here.")


def tab_verdicts():
    st.header("❤️ Verdicts — your shortlist")
    st.markdown("Mark tabs as you browse and they collect here. "
                "Session-only — export before closing the tab if you want to keep them.")
    verdicts = st.session_state.get("verdicts", {})
    rows = []
    for tab_id, (label, what) in TABS.items():
        if tab_id in ("overview", "verdicts"):
            continue
        rows.append({"Tab": label, "What": what, "Verdict": verdicts.get(tab_id, "—")})
    df = pd.DataFrame(rows)
    loved = df[df["Verdict"] == "❤️ Love it"]
    c = st.columns(3)
    c[0].metric("❤️ Loved", len(loved))
    c[1].metric("🤔 Maybe", (df["Verdict"] == "🤔 Maybe").sum())
    c[2].metric("⏭ Skipped", (df["Verdict"] == "⏭ Skip").sum())
    st.dataframe(df, use_container_width=True, hide_index=True, height=340)
    export = {"exported_at": now_str(), "verdicts": rows}
    st.download_button("⬇ Export verdicts JSON",
                       json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name="other-verdicts.json", mime="application/json",
                       key="dl-verdicts-json")
    download_csv(df, "other-verdicts.csv", "your own session verdicts")
    if len(loved):
        st.success("Loved so far: " + ", ".join(loved["Tab"]) +
                   ". Export above to keep this list after the session ends.")


RENDER = {
    "overview": tab_overview, "datagov": tab_datagov, "flydata": tab_flydata,
    "arnona": tab_arnona, "cbs_prices": tab_cbs_prices, "cbs_series": tab_cbs_series,
    "boi": tab_boi, "weather": tab_weather, "knesset": tab_knesset,
    "budget": tab_budget, "buses": tab_buses, "alerts": tab_alerts,
    "tlv_gis": tab_tlv_gis, "municipal": tab_municipal, "planning": tab_planning,
    "catalogue": tab_catalogue, "verdicts": tab_verdicts,
}

# ---------------------------------------------------------------- shell
# Segmented navigation = tabs that lazy-load: only the chosen tab runs,
# so we never fetch 15 APIs on page load.
labels = [TABS[k][0] for k in TABS]
ids = list(TABS)
# Shareable view state: the open tab lives in the URL as ?tab=<id>, so a copied
# link reopens the same view. Unknown ids fall back to the overview.
qp = st.query_params
want = qp.get("tab") if isinstance(qp.get("tab"), str) else ""
start = labels[ids.index(want)] if want in ids else labels[0]
try:
    # wrap=False: one swipeable row instead of 8 wrapped rows on a phone
    picked = st.segmented_control("Resource tabs", labels, default=start,
                                  key="nav", label_visibility="collapsed",
                                  wrap=False)
except Exception:
    picked = st.radio("Resource tabs", labels, horizontal=True, index=labels.index(start),
                      key="nav", label_visibility="collapsed")
tab_id = ids[labels.index(picked)] if picked in labels else "overview"
if qp.get("tab") != tab_id:
    qp["tab"] = tab_id
trust_strip()
if tab_id not in ("overview", "verdicts"):
    verdict(tab_id, "top")
RENDER[tab_id]()
if tab_id not in ("overview", "verdicts"):
    verdict(tab_id, "bottom")
st.caption("other.ziondata.link · a ziondata playground · data belongs to its sources, "
           "credited on every tab · index: github.com/danielrosehill/Israel-Open-Data-Resources")
