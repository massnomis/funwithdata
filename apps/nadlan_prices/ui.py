"""The page's look and its shared parts: styles, navigation, the place card and the charts."""

from __future__ import annotations

import html
import re

import altair as alt
import pandas as pd
import streamlit as st

INK = "#10242f"
MUTED = "#52656f"
LINE = "#d9e0e2"
ACCENT = "#0f6b8f"  # keep in step with primaryColor in .streamlit/config.toml
UP = "#d63b3b"  # prices rose: red
DOWN = "#0f7a45"  # prices fell: green
AVERAGE = "#98a6ad"
SERIES = ["#0f6b8f", "#d9822b", "#6b4c9a", "#3a8a4d"]

# Section -> (label, {view: label}). A section with one view shows no second row.
SECTIONS: dict[str, tuple[str, dict[str, str]]] = {
    "map": ("Map", {"map": "Map", "rankings": "Rankings"}),
    "town": ("Town", {"place": "Town"}),
    "compare": ("Compare", {"compare": "Side by side", "rooms": "Extra room cost"}),
    "sales": (
        "Sales & streets",
        {
            "streets": "Hot streets",
            "deals": "Recent sales",
            "breakdown": "By size and age",
            "hoods": "Price per m²",
        },
    ),
    "value": (
        "Value a home",
        {"estimate": "Estimate a home price", "lookup": "Plot lookup", "pro": "Investment analysis"},
    ),
    "more": (
        "Trends & building",
        {
            "history": "Since 1998",
            "cbs": "Price index",
            "urban": "Urban renewal",
            "lotteries": "Lotteries",
            "tenders": "Land tenders",
            "about": "About the data",
        },
    ),
}
# Views that follow the Buy/Rent, Towns/Neighbourhoods and size choices.
FILTERED = {"map", "rankings", "place", "compare", "rooms"}

CSS = f"""<style>
.block-container{{padding:1.2rem 2rem 3rem;max-width:1280px}}
[data-testid="stElementContainer"]:has(style):not(:has(.section-loading)),[data-testid="stElementContainer"]:has([data-testid="stHtml"] script){{position:absolute;height:0;overflow:hidden}}
[data-testid="stHeader"]{{background:transparent}}
h1{{font-size:1.65rem !important;letter-spacing:-.015em;padding:0 !important;margin:0}}
h2{{font-size:1.35rem !important}} h3{{font-size:1.1rem !important;padding-top:.6rem}}
body, .stApp{{font-variant-numeric:tabular-nums}}
h1::before{{content:"";display:inline-block;width:.95em;height:.95em;margin-right:.45rem;vertical-align:-.08em;border-radius:6px;
  background:linear-gradient({ACCENT},{ACCENT}) 0 0/100% 100%;
  -webkit-mask:linear-gradient(#000 0 0) 8% 100%/22% 45% no-repeat,linear-gradient(#000 0 0) 50% 100%/22% 72% no-repeat,linear-gradient(#000 0 0) 92% 100%/22% 100% no-repeat}}
.promise{{font-size:1.05rem;font-weight:600;color:{INK};margin:.2rem 0 0}}
[data-testid="stButtonGroup"] button[aria-checked="true"]{{background:{ACCENT} !important;border-color:{ACCENT} !important}}
[data-testid="stButtonGroup"] button[aria-checked="true"] p{{color:#fff !important}}
.st-key-nav button[aria-checked="true"]{{background:transparent !important;border-color:transparent !important;border-bottom-color:{ACCENT} !important}}
.st-key-nav button[aria-checked="true"] p{{color:{ACCENT} !important}}
.top{{margin-bottom:.7rem !important}}
[class*="st-key-country_map"]{{max-width:620px}}
@media (min-width:641px){{
  .st-key-filters [data-testid="stHorizontalBlock"]{{gap:.75rem}}
  .st-key-filters [data-testid="stColumn"]:nth-child(-n+2){{flex:0 0 auto !important;width:auto !important;min-width:max-content !important}}
  .st-key-filters [data-testid="stColumn"]:nth-child(n+3){{flex:0 1 250px !important}}
}}
.fresh{{color:{MUTED};font-size:.85rem;margin:.15rem 0 0}}
.trust-line{{font-size:.82rem;color:{MUTED};margin:.3rem 0 0;max-width:92ch}}
.he-under{{font-size:.9rem;color:{MUTED};margin:.15rem 0 0;direction:rtl;text-align:right}}
[lang='he']{{unicode-bidi:isolate}}
.he-inline{{direction:rtl}}
.he-inline{{font-size:.85rem;color:{MUTED};margin-inline-start:.35rem}}
.honesty-badge{{border:1px solid {LINE};border-radius:999px;padding:.05rem .55rem;font-size:.8rem}}
.chip-dot{{display:inline-block;width:7px;height:7px;border-radius:50%;background:{ACCENT};margin-right:.35rem;vertical-align:middle}}
.foot-note{{font-size:.82rem;color:{MUTED};max-width:92ch}}
.st-key-nav{{border-bottom:1px solid {LINE};margin-top:.7rem}}
.st-key-nav [data-testid="stButtonGroup"] > div{{gap:.4rem 1.6rem !important;flex-wrap:wrap;overflow-x:visible}}
.st-key-nav button{{min-height:44px;background:transparent !important;border:0 !important;border-radius:0 !important;
  border-bottom:3px solid transparent !important;padding:.2rem .1rem !important;margin:0 !important;flex:0 0 auto}}
.st-key-nav button p{{font-size:1.02rem;font-weight:600;color:{MUTED}}}
.st-key-nav button[aria-checked="true"]{{border-bottom-color:{ACCENT} !important}}
.st-key-nav button[aria-checked="true"] p{{color:{ACCENT};font-weight:800}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{{color:{MUTED} !important;opacity:1 !important;font-size:.9rem;max-width:78ch}}
.stMain .stButton{{margin-top:.5rem}}
/* Keyboard focus must be visible on every control, including the borderless nav. */
.stApp :focus-visible{{outline:3px solid {ACCENT} !important;outline-offset:2px !important}}
/* 44px tap targets beyond the nav: buttons, inputs, expanders, tabs, tick boxes. */
.stButton button,.stDownloadButton button,.stLinkButton a,
[data-testid="stExpander"] summary,[data-testid="stTabs"] [role="tab"]{{min-height:44px}}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input{{min-height:44px}}
[data-testid="stCheckbox"] label,[data-testid="stRadio"] label,
[data-testid="stToggle"] label{{min-height:44px;display:flex;align-items:center}}
.chip.warn{{color:#8a5a00;border-color:#c9901f88;background:#c9901f18;font-weight:600}}
.ends{{display:flex;justify-content:space-between;font-size:.8rem;color:{MUTED}}}
.rooms em{{display:block;font-style:normal;font-size:.8rem}} .rooms em.up{{color:{UP}}} .rooms em.down{{color:{DOWN}}}
[data-testid="stDeckGlJsonChart"]{{background:#eef1f1;border-radius:12px}}
.st-key-phone_list,[class*="st-key-phone_"]{{display:none}}
.keys{{display:flex;flex-wrap:wrap;gap:.2rem .9rem;font-size:.85rem;margin:0 0 .2rem}}
.keys i{{display:inline-block;width:14px;height:4px;border-radius:2px;vertical-align:middle;margin-right:.3rem}}
.rows{{list-style:none;margin:0;padding:0}}
.rows li{{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:.1rem .8rem;padding:.55rem 0;border-bottom:1px solid {LINE};margin:0}}
.rows b{{text-align:right;white-space:nowrap}} .rows small{{color:{MUTED};font-size:.82rem}}
.rows small.r{{text-align:right}}
.estimate .range{{position:relative;height:10px;border-radius:5px;background:{LINE};margin:.9rem 0 .3rem}}
.estimate .range i{{position:absolute;top:-4px;width:5px;height:18px;margin-left:-2px;border-radius:2px;background:{INK}}}
.st-key-filters [data-testid="stHorizontalBlock"]{{align-items:center}}
[data-testid="stMetric"]{{background:#fff;border:1px solid {LINE};border-radius:12px;padding:.7rem .9rem}}
[data-testid="stMetricValue"]{{font-size:1.55rem;font-weight:700}}
.card{{background:#fff;border:1px solid {LINE};border-radius:14px;padding:1rem 1.15rem;margin-bottom:.4rem}}
.card .where{{font-size:1rem;font-weight:600;color:{INK}}}
.card .price{{font-size:2.5rem;font-weight:800;line-height:1.1;letter-spacing:-.02em;color:{INK}}}
.card .what{{font-size:.82rem;color:{MUTED}}}
.facts{{display:flex;flex-wrap:wrap;gap:.35rem .5rem;margin:.55rem 0 0}}
.chip{{border:1px solid {LINE};border-radius:999px;padding:.1rem .65rem;font-size:.85rem;overflow-wrap:anywhere;max-width:100%;box-sizing:border-box}}
.heat-list{{list-style:none;margin:0;padding:0}}
.heat-list li{{display:flex;align-items:center;justify-content:space-between;gap:.8rem;padding:.42rem 0;border-bottom:1px solid {LINE};margin:0;min-width:0}}
.heat-name{{flex:1 1 auto;min-width:0;overflow-wrap:anywhere}}
.heat-chip{{flex:0 1 auto;min-width:0;max-width:62%;height:28px;line-height:28px;box-sizing:border-box;border-radius:999px;padding:0 .65rem;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:center}}
.row-chip{{display:inline-block;max-width:100%;height:28px;line-height:28px;box-sizing:border-box;border-radius:999px;padding:0 .6rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;vertical-align:middle}}
.chip.up{{color:{UP};border-color:{UP};background:#fff}}
.chip.down{{color:{DOWN};border-color:{DOWN};background:#fff}}
.rooms{{display:grid;grid-template-columns:repeat(3,1fr);gap:.5rem;margin-top:.8rem;border-top:1px solid {LINE};padding-top:.7rem}}
.rooms b{{display:block;font-size:1.05rem}} .rooms span{{font-size:.78rem;color:{MUTED}}}
.strip{{position:relative;height:30px;margin-top:.9rem}}
.strip i{{position:absolute;top:8px;width:1px;height:14px;background:{LINE};opacity:1}}
.strip i.me{{top:0;width:4px;height:30px;margin-left:-2px;opacity:1;background:{INK};border-radius:2px}}
.strip-ends{{display:flex;justify-content:space-between;font-size:.75rem;color:{MUTED}}}
.top{{list-style:none;margin:0;padding:0}}
.top li{{display:flex;justify-content:space-between;gap:.8rem;padding:.42rem 0;border-bottom:1px solid {LINE};margin:0}}
.top li b{{white-space:nowrap}}
.legend{{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:.2rem 0 .15rem}}
.legend div{{flex:1}}
.legend-labels{{display:flex;justify-content:space-between;font-size:.8rem;color:{MUTED}}}
.legend-labels{{flex-wrap:wrap;gap:.1rem .6rem}}
.legend-labels span{{overflow-wrap:anywhere}}
/* Legend above a map: keep its right end clear of the chart's fullscreen
   toolbar, which overlays the top-right corner below it. */
.map-legend{{padding-right:3rem;margin-bottom:.35rem;box-sizing:border-box}}
.section-loading{{display:flex;align-items:center;gap:.7rem;min-height:52px;box-sizing:border-box;
  font-size:1.05rem;font-weight:700;color:{INK};background:#e8f1f5;border:1px solid {ACCENT};
  border-radius:12px;padding:.8rem 1.1rem;margin:.8rem 0}}
.section-loading::before{{content:"";flex:0 0 auto;width:20px;height:20px;border-radius:50%;
  border:3px solid {LINE};border-top-color:{ACCENT};animation:section-spin .8s linear infinite}}
@keyframes section-spin{{to{{transform:rotate(360deg)}}}}
@media (prefers-reduced-motion:reduce){{.section-loading::before{{animation:none}}}}
/* While a section loads, Streamlit marks the previous one's containers
   data-stale="true" (verified in a local 1.69 DOM, computed opacity
   follows this rule); a gentler fade reads as loading, not as broken.
   On a section switch the placeholder's hide-stale style overrides this. */
[data-stale="true"]{{opacity:.6 !important;transition:opacity .15s ease}}
.place-name{{overflow-wrap:anywhere}}
.top li span,.rows li span{{min-width:0;overflow-wrap:anywhere}}
/* The map's tooltip layer sits in the page flow; pin it over the map so tips land by the pointer. */
.deck-widget-container{{position:absolute !important;inset:0;width:100%;height:100%;pointer-events:none}}
[data-testid='stDeckGlJsonChart'] div{{overflow:visible !important}}
@media (max-width:640px){{
  .block-container{{padding:.8rem .9rem 2rem}}
  h1{{font-size:1.3rem !important}}
  .st-key-nav [data-testid="stElementContainer"],.st-key-nav [data-testid="stButtonGroup"],
  .st-key-nav [data-testid="stButtonGroup"] > div{{width:100% !important}}
  .st-key-nav [data-testid="stButtonGroup"] [role="radiogroup"]{{width:100%;justify-content:flex-start;gap:.2rem .9rem !important;flex-wrap:wrap;overflow-x:visible}}
  .st-key-nav button p{{font-size:.88rem;white-space:nowrap}}
  [data-testid="stButtonGroup"] button{{min-height:44px}}
  .st-key-nav button{{padding:.2rem .15rem !important;min-width:0 !important}}
  [class*="st-key-phone_"]{{display:block}}
  .st-key-pair [data-testid="stHorizontalBlock"]{{flex-direction:row;flex-wrap:wrap;gap:.45rem}}
  .st-key-pair [data-testid="stColumn"]{{min-width:0 !important;flex:1 1 47% !important}}
  .st-key-pair [data-testid="stColumn"]:nth-child(1){{flex-basis:100% !important}}
  [class*="st-key-desk_"]{{display:none}}
  .card .price{{font-size:2.1rem}}
  .fresh{{font-size:.78rem}}
  .st-key-filters [data-testid="stHorizontalBlock"]{{flex-direction:row;flex-wrap:wrap;gap:.45rem}}
  .st-key-filters [data-testid="stColumn"]{{min-width:0 !important}}
  .st-key-filters [data-testid="stColumn"]:nth-child(1){{flex:1 1 32% !important}}
  .st-key-filters [data-testid="stColumn"]:nth-child(2){{flex:1 1 62% !important}}
  .st-key-filters [data-testid="stColumn"]:nth-child(n+3){{flex:1 1 47% !important}}
  /* The map's wrappers keep the desktop height unless told: that left a blank half screen. */
  [data-testid="stElementContainer"]:has([data-testid="stDeckGlJsonChart"]),
  [data-testid="stElementContainer"]:has([data-testid="stDeckGlJsonChart"]) [data-testid="stFullScreenFrame"],
  [data-testid="stElementContainer"]:has([data-testid="stDeckGlJsonChart"]) [data-testid="stFullScreenFrame"] > div,
  [data-testid="stDeckGlJsonChart"]{{height:430px !important;min-height:0 !important;flex:0 0 auto !important}}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]){{flex-direction:row;flex-wrap:wrap;gap:.5rem}}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]{{
    min-width:calc(50% - .3rem) !important;width:calc(50% - .3rem) !important;flex:1 1 calc(50% - .3rem) !important}}
  [data-testid="stMetric"]{{padding:.5rem .65rem}}
  [data-testid="stMetricValue"]{{font-size:1.25rem}}
  [data-testid="stElementToolbar"]{{display:none}}
}}
</style>"""


def styles() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def navigation() -> str:
    """Draw the section row (and the view row where a section has several) and return the view."""
    with st.container(key="nav"):
        section = st.segmented_control(
            "Section",
            list(SECTIONS),
            format_func=lambda s: SECTIONS[s][0],
            default="map",
            required=True,
            key="section",
            bind="query-params",
            label_visibility="collapsed",
        )
    views = SECTIONS[section][1]
    if len(views) == 1:
        return next(iter(views))
    return st.pills(
        "View",
        list(views),
        format_func=views.get,
        default=next(iter(views)),
        required=True,
        key=f"view_{section}",
        persist_state="session",
        label_visibility="collapsed",
    )


def go(section: str) -> None:
    """Button callback: open another section."""
    st.session_state["section"] = section


def go_view(section: str, view: str) -> None:
    """Button callback: open one specific view inside a section."""
    st.session_state["section"] = section
    st.session_state[f"view_{section}"] = view


# Two-phase section switch. Streamlit keeps the previous section's DOM on
# screen, marked stale, until the new run emits elements replacing it, and
# elements never re-emitted are removed only when a run finishes. Heavy work
# inside the new section (cold-cache street maths) therefore left the old
# section fully visible underneath. So a switch first completes a short run
# that emits only header, nav and a named loading placeholder -- finishing
# that run removes the old section -- then reruns to render the new section
# over the placeholder instead of over the old map.
RENDERED_PAGE = "_rendered_page"
PENDING_PAGE = "_pending_page"


def view_label(page: str) -> str:
    """Visitor-facing name of a view, for the loading placeholder."""
    for section_label, views in SECTIONS.values():
        if page in views:
            label = views[page]
            return label if label == section_label else f"{section_label} · {label}"
    return page


def switch_phase(state, page: str) -> str:
    """Decide this run's phase for `page`: "placeholder" or "render".

    First load and direct query-param entry render directly (nothing stale
    to clear). A switch to a different page goes through the placeholder
    exactly once; the rerun that follows renders. Same-page reruns (filter
    and widget changes) always render, so there is no rerun loop.
    """
    if state.get(PENDING_PAGE) == page:
        state[PENDING_PAGE] = None
        state[RENDERED_PAGE] = page
        return "render-after-switch"
    rendered = state.get(RENDERED_PAGE)
    if rendered is None or rendered == page:
        state[RENDERED_PAGE] = page
        return "render"
    state[PENDING_PAGE] = page
    return "placeholder"


# Both phases hide stale elements: phase 1's delta may be the only one a
# slow connection delivers before the heavy render, and phase 2 covers the
# race where phase 1's delta loses to the superseding rerun.
PHASE1_HIDE_STALE = True


def loading_placeholder(page: str, hide_stale: bool = False):
    """Unmistakable named loading state shown while the new section renders.

    Returns the slot so the caller can clear it once the section has
    rendered. The hide-stale <style> is emitted as its own element, never
    inside the placeholder's markdown: the stylesheet collapses any
    element container holding a <style> to zero height (that rule hides
    style-only elements), which clipped the placeholder itself when the
    two shared a container -- live, the loading text was in the DOM but
    never visibly rendered. The CSS rule also exempts .section-loading
    containers as a second guard.
    """
    if hide_stale:
        st.markdown(
            "<style>[data-stale=\"true\"]{opacity:0 !important}</style>",
            unsafe_allow_html=True,
        )
    slot = st.empty()
    slot.markdown(
        f"<p class='section-loading' role='status' aria-live='polite'>"
        f"Loading {esc(view_label(page))}…</p>",
        unsafe_allow_html=True,
    )
    return slot


# The server placeholder can only paint after a round trip, so on a real
# connection the old section sat fully visible under the new tab for the
# whole latency (195-364ms measured live). This click handler reacts in
# the browser at click time: a named loading banner appears and the old
# section dims immediately, then hands over to the server placeholder
# (or the finished render) when it arrives. Same st.html mechanism the
# map tooltip flip already uses; no new dependency.
SWITCH_FEEDBACK_JS = """
<script>
if (!window.nadlanSwitchFeedback) {
  window.nadlanSwitchFeedback = true;
  const clear = () => {
    const banner = document.getElementById("nadlan-switch-banner");
    if (banner) banner.remove();
    document.querySelectorAll("[data-nadlan-dimmed]").forEach(el => {
      el.style.removeProperty("opacity"); el.removeAttribute("data-nadlan-dimmed");
    });
    if (window.nadlanSwitchTimer) { clearInterval(window.nadlanSwitchTimer); window.nadlanSwitchTimer = null; }
  };
  document.addEventListener("click", event => {
    const button = event.target.closest(
      '.st-key-nav button, [class*="st-key-view_"] button');
    if (!button || button.disabled || button.getAttribute("aria-checked") === "true") return;
    const label = button.innerText.trim();
    if (!label) return;
    clear();
    const banner = document.createElement("div");
    banner.id = "nadlan-switch-banner";
    banner.setAttribute("role", "status");
    banner.setAttribute("aria-live", "polite");
    banner.style.cssText = "position:fixed;top:64px;left:50%;transform:translateX(-50%);"
      + "z-index:1000000;width:min(560px,92vw);box-sizing:border-box;display:flex;"
      + "align-items:center;gap:.7rem;min-height:52px;padding:.8rem 1.1rem;"
      + "background:#10242f;color:#fff;font-size:1.05rem;font-weight:700;"
      + "border-radius:12px;box-shadow:0 8px 28px rgba(16,36,47,.35)";
    const spin = document.createElement("span");
    spin.style.cssText = "flex:0 0 auto;width:20px;height:20px;border-radius:50%;"
      + "border:3px solid rgba(255,255,255,.35);border-top-color:#fff;"
      + "animation:nadlan-switch-spin .8s linear infinite";
    if (!document.getElementById("nadlan-switch-spin-style")) {
      const style = document.createElement("style");
      style.id = "nadlan-switch-spin-style";
      style.textContent = "@keyframes nadlan-switch-spin{to{transform:rotate(360deg)}}"
        + "@media (prefers-reduced-motion:reduce){#nadlan-switch-banner span{animation:none !important}}";
      document.head.appendChild(style);
    }
    banner.append(spin, document.createTextNode("Loading " + label + "\\u2026"));
    document.body.appendChild(banner);
    const nav = document.querySelector(".st-key-nav");
    document.querySelectorAll('[data-testid="stElementContainer"]').forEach(el => {
      if (el.contains(button) || (nav && el.contains(nav))) return;
      if (nav && !(nav.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)) return;
      // !important so the stale-fade rule (opacity .6 !important) cannot
      // brighten the old section back up during the round trip.
      el.style.setProperty("opacity", ".15", "important");
      el.setAttribute("data-nadlan-dimmed", "1");
    });
    const started = Date.now();
    let sawStale = false;
    window.nadlanSwitchTimer = setInterval(() => {
      const placeholder = document.querySelector(".section-loading");
      const placeholderVisible = placeholder
        && placeholder.getBoundingClientRect().height > 0
        && placeholder.closest('[data-testid="stElementContainer"]')
             .getBoundingClientRect().height > 0;
      if (document.querySelector('[data-stale="true"]')) sawStale = true;
      const elapsed = Date.now() - started;
      // Hand over to the server placeholder once it is visibly painted;
      // otherwise clear when the run finishes (stale marks gone), with
      // a hard cap so the banner can never stick over a finished page.
      if (placeholderVisible || (sawStale && !document.querySelector('[data-stale="true"]') && elapsed > 400)
          || elapsed > 8000) clear();
    }, 50);
  }, true);
}
</script>
"""


def switch_feedback() -> None:
    """Install the click-time loading banner/dim (see SWITCH_FEEDBACK_JS)."""
    st.html(SWITCH_FEEDBACK_JS, unsafe_allow_javascript=True)


def esc(value) -> str:
    return html.escape(str(value))


_HEBREW_RUN = re.compile(r"[\u0590-\u05ff][\u0590-\u05ff \-'\u05f3\u05f4]*[\u0590-\u05ff]|[\u0590-\u05ff]")


def esc_bidi(value) -> str:
    """Escaped text with each Hebrew run marked lang/dir, so bilingual place
    names ("Haifa \u00b7 \u05d7\u05d9\u05e4\u05d4") read and align correctly."""
    return _HEBREW_RUN.sub(
        lambda m: f"<span lang='he' dir='rtl'>{html.escape(m.group(0))}</span>",
        html.escape(str(value)),
    )


def change_chip(pct: float | None) -> str:
    if pct is None or pd.isna(pct):
        return ""
    if round(pct, 1) == 0:
        return "<span class='chip'>No change in a year</span>"
    cls, arrow = ("up", "▲") if pct > 0 else ("down", "▼")
    return f"<span class='chip {cls}'>{arrow} {abs(pct):.1f}% in a year</span>"


def against_average(ratio: float | None) -> str:
    if ratio is None or pd.isna(ratio):
        return ""
    pct = round((ratio - 1) * 100)
    words = "Same as the Israel average"
    if pct:
        words = f"{abs(pct)}% {'above' if pct > 0 else 'below'} the Israel average"
    return f"<span class='chip'>{words}</span>"


def strip(values: pd.Series, mine: float, fmt, what: str) -> str:
    """Where one place sits among all of them: a tick per place, the chosen one tall."""
    clean = values.dropna()
    if len(clean) < 3 or pd.isna(mine):
        return ""
    lo, hi = float(clean.quantile(0.02)), float(clean.quantile(0.98))
    span = (hi - lo) or 1.0

    def at(v: float) -> float:
        return round(min(max((v - lo) / span, 0.0), 1.0) * 100, 1)

    ticks = "".join(f"<i style='left:{at(v)}%'></i>" for v in clean)
    share = round((clean < mine).mean() * 100)
    return (
        f"<div class='strip' role='img' aria-label='Dearer than {share}% of {what}'>{ticks}"
        f"<i class='me' style='left:{at(mine)}%'></i></div>"
        f"<div class='strip-ends'><span>{fmt(lo)}</span><span>Dearer than {share}% of {what}</span>"
        f"<span>{fmt(hi)}</span></div>"
    )


def card(where: str, price: str, what: str, chips: str, extra: str = "") -> None:
    st.markdown(
        f"<div class='card'><div class='where'>{esc_bidi(where)}</div>"
        f"<div class='price'>{esc(price)}</div><div class='what'>{esc(what)}</div>"
        f"<div class='facts'>{chips}</div>{extra}</div>",
        unsafe_allow_html=True,
    )


def money_axis(rent: bool) -> alt.Axis:
    expr = (
        "'₪' + format(datum.value, ',.0f')"
        if rent
        else "datum.value >= 1000000 ? '₪' + format(datum.value / 1000000, '.1~f') + 'M' "
        ": '₪' + format(datum.value / 1000, ',.0f') + 'K'"
    )
    return alt.Axis(labelExpr=expr, title=None, tickCount=5)


def takeaway(frame: pd.DataFrame, place: str) -> str:
    """One sentence from the first and last figure on screen, for the place and the country."""
    bits = []
    for column, name in (("price", str(place).split(" · ")[0]), ("country_price", "Israel average")):
        if column not in frame:
            continue
        have = frame.dropna(subset=[column]).sort_values("date")
        if len(have) < 2 or not have[column].iloc[0]:
            continue
        change = (have[column].iloc[-1] / have[column].iloc[0] - 1) * 100
        verb = "rose" if change >= 0 else "fell"
        since = f" since {have['date'].iloc[0]:%Y}" if not bits else ""
        bits.append(f"{name} {verb} {abs(change):.0f}%{since}")
    return f"**{'; '.join(bits)}.**" if bits else ""


def price_chart(frame: pd.DataFrame, rent: bool, colors: list[str], height: int = 300) -> None:
    """Lines over time. ``frame`` is indexed by date with one column per line. A quarter with no
    figure leaves a gap. The key is plain HTML so long names wrap on a phone."""
    frame = frame.rename(columns=lambda name: str(name).split(" · ")[0])
    names = list(frame.columns)
    st.markdown(
        "<div class='keys'>"
        + "".join(
            f"<span><i style='background:{c}' aria-hidden='true'></i>{esc_bidi(n)}</span>"
            for n, c in zip(names, colors, strict=False)
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    long = frame.rename_axis("date").reset_index().melt("date", var_name="line", value_name="price")
    long["date"] = pd.to_datetime(long["date"])
    nearest = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(long).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y", labelOverlap=True, tickCount="year")),
        y=alt.Y("price:Q", axis=money_axis(rent), scale=alt.Scale(zero=False, nice=True)),
        color=alt.Color(
            "line:N", scale=alt.Scale(domain=names, range=colors[: len(names)]), legend=None
        ),
    )
    dots = base.mark_point(filled=True, size=70).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("date:T", title="Quarter", format="%b %Y"),
            alt.Tooltip("line:N", title="Place"),
            alt.Tooltip("price:Q", title="Price ₪", format=",.0f"),
        ],
    )
    bridge = base.transform_filter("isValid(datum.price)").mark_line(
        strokeWidth=1.5, strokeDash=[3, 4], opacity=1
    )
    chart = bridge + base.mark_line(strokeWidth=2.5) + dots.add_params(nearest)
    st.altair_chart(chart.properties(height=height), width="stretch")


def is_phone() -> bool:
    """A guess from the browser's own description, for choices CSS cannot make (map zoom)."""
    try:
        return "Mobi" in st.context.headers.get("User-Agent", "")
    except Exception:  # no request behind a test run
        return False


def span_start(key: str) -> pd.Timestamp | None:
    """The 5 / 10 years / all control above a history chart; None means everything."""
    span = st.segmented_control(
        "Years shown",
        ["5 years", "10 years", "Since 1998"],
        default="10 years",
        required=True,
        key=key,
        persist_state="session",
        label_visibility="collapsed",
    )
    if span == "Since 1998":
        return None
    return pd.Timestamp.today().normalize() - pd.DateOffset(years=int(span.split()[0]))


def ink_on(r: int, g: int, b: int) -> str:
    """Readable text colour on a solid ramp colour."""
    return "#10242f" if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else "#ffffff"


def phone_rows(key: str, rows: list[tuple[str, str, str, str]], fills=None) -> None:
    """The narrow-screen stand-in for a wide table: (name, figure, detail, detail) per row.
    ``fills`` optionally colours each figure as a solid ramp chip (RGBA per row)."""
    def figure(b: str, fill) -> str:
        if not fill:
            return f"<b>{esc(b)}</b>"
        r, g, bl = fill[:3]
        return (
            f"<b class='row-chip' title='{esc(b)}' style='background:rgb({r},{g},{bl});"
            f"color:{ink_on(r, g, bl)}'>{esc(b)}</b>"
        )

    body = "".join(
        f"<li><span>{esc_bidi(a)}</span>{figure(b, fill)}<small>{esc_bidi(c)}</small>"
        f"<small class='r'>{esc_bidi(d)}</small></li>"
        for (a, b, c, d), fill in zip(rows, fills or [None] * len(rows), strict=True)
    )
    with st.container(key=f"phone_{key}"):
        st.markdown(f"<ul class='rows'>{body}</ul>", unsafe_allow_html=True)
