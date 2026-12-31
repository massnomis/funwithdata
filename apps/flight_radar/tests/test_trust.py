"""Slice E1 trust strip, About text, coverage and shareable/saved views for Sky Radar."""

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trust  # noqa: E402

TZ = ZoneInfo("Asia/Jerusalem")
NOW = datetime(2026, 12, 28, 18, 0, 0, tzinfo=TZ)


def test_fresh_strip_has_all_four_parts_and_no_stale_word():
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 5, "2026-12-28T15:55:00+00:00", True, 250)
    for english, hebrew in (("Source", "מקור"), ("Updated / data as of", "עודכן / נכון ל"),
                            ("Coverage", "כיסוי"), ("Caveat", "הסתייגות")):
        assert f"<b>{english} · <span lang='he' dir='rtl'>{hebrew}</span>:</b>" in out
    assert "adsb.lol" in out and "OpenSky Network" in out
    assert "5 s old" in out and "5 min old" in out
    assert "Stale" not in out


def test_nothing_loaded_says_so_instead_of_a_clock():
    out = trust.trust_strip_html(NOW, None, None, True, 250)
    assert "live positions not loaded yet" in out
    assert "worldwide snapshot not loaded yet" in out
    assert "Stale" not in out


def test_old_live_and_old_snapshot_are_flagged_in_words():
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 600, "2026-12-28T14:00:00+00:00", True, 250)
    assert "10 min old" in out and "120 min old" in out
    assert "<b>Stale · <span lang='he' dir='rtl'>לא עדכני</span>:</b>" in out and "last good copy" in out


def test_world_off_leaves_the_snapshot_out():
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 1, None, False, 250)
    assert "worldwide snapshot" not in out.split("Updated / data as of")[1].split("<b>Coverage")[0]
    assert "not loaded yet" not in out


def test_coverage_states_radius_and_limit():
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 1, None, False, 500)
    assert "500 NM" in out and "1000 km" in out


def test_preset_url_round_trips_only_non_defaults():
    assert trust.preset_url("", "europe", 250) == trust.BASE_URL
    url = trust.preset_url("ELY", "world", 500)
    assert url.startswith(trust.BASE_URL + "?")
    assert "find=ELY" in url and "view=world" in url and "radius=500" in url
    assert trust.preset_url("  ", "israel", 250) == trust.BASE_URL + "?view=israel"


def test_about_names_every_required_part():
    text = trust.about_markdown()
    for word in ("**Source**", "**Vintage**", "**Unit**", "**Caveats**", "**Citation**",
                 "**What this can't tell you**", "data.gov.il", "not for navigation"):
        assert word in text


def test_about_attribution_names_terms_without_claiming_a_licence():
    text = trust.about_markdown()
    assert "**Attribution and terms**" in text
    for source in ("adsb.lol", "OpenSky Network", "adsbdb"):
        assert source in text.split("**Attribution and terms**")[1]
    assert 'licence "Other (Open)"' in text
    assert "No licence is claimed here for the other feeds" in text
    assert "each source's own terms" in text


def test_presets_widget_keeps_the_link_local_and_quotes_it():
    url = "https://flights.ziondata.link/?find=ELY&view=world"
    out = trust.presets_html(url)
    assert "localStorage" in out and "navigator.clipboard" in out
    assert "https://flights.ziondata.link/?find=ELY&view=world" in out



def test_shell_text_names_scope_freshness_and_sources():
    text = trust.SHELL_TEXT
    for phrase in (
        "Every Israeli airline flight in the air",
        "250 NM",
        "adsb.lol",
        "OpenSky Network snapshot",
        "15 minutes old",
        "adsbdb",
        "Israel Airports Authority",
        "data.gov.il",
        "Nothing here is for navigation",
    ):
        assert phrase in text, phrase


def test_app_passes_the_shell_text_to_the_preview():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert "shell=trust.SHELL_TEXT" in app


def test_future_dated_live_and_snapshot_are_flagged_not_just_now():
    out = trust.trust_strip_html(
        NOW, NOW.timestamp() + 3600, "2026-12-28T17:00:00+00:00", True, 250
    )
    assert "in the future" in out and "real age is unknown" in out
    assert "just now" not in out and "0 min old" not in out
    assert "<b>Stale · <span lang='he' dir='rtl'>לא עדכני</span>:</b>" in out and "future-dated" in out


def test_small_clock_skew_still_reads_as_fresh():
    out = trust.trust_strip_html(NOW, NOW.timestamp() + 30, None, False, 250)
    assert "just now" in out and "Stale" not in out
def test_shell_text_carries_a_hebrew_paragraph():
    assert "כל טיסות החברות הישראליות" in trust.SHELL_TEXT
    assert "לא לניווט ולא לחירום" in trust.SHELL_TEXT


def test_flight_url_is_a_per_flight_permalink():
    assert trust.flight_url("ELY001") == trust.BASE_URL + "?flight=ELY001"
    assert trust.flight_url(" 4X-EDM ") == trust.BASE_URL + "?flight=4X-EDM"
    assert trust.flight_url("") == trust.BASE_URL
    assert trust.flight_url("A B") == trust.BASE_URL + "?flight=A+B"


def test_degraded_line_quota_says_what_is_shown_and_when_it_resumes():
    out = trust.degraded_line(NOW, 42, True, "2026-12-28T15:50:00+00:00")
    assert "rate-limiting" in out and "resumes in about 42 s" in out
    assert "worldwide snapshot taken 17:50" in out and "10 min old" in out
    assert "last good copy, not current" in out and "השידור החי מושהה" in out


def test_degraded_line_feed_down_and_world_off_never_fakes_freshness():
    out = trust.degraded_line(NOW, 0, False, None)
    assert "not responding" in out and "worldwide layer is off" in out
    assert "resumes" not in out
    out2 = trust.degraded_line(NOW, 5, True, None)
    assert "has not loaded either" in out2


def test_app_hebrew_a11y_and_phone_smoke():
    """Source-level smoke (no rendered check): bilingual controls/tabs, focus and
    touch targets at phone width, map text alternative, degraded banner wiring."""
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    for phrase in (
        "dir='rtl' lang='he'", "Find a flight · חיפוש טיסה", "Live map · מפה חיה",
        "Worldwide · בעולם", "aria-label='Feed status'", "fr-degraded",
        "trust.degraded_line(", "trust.flight_url(", "fr-sr-only",
        "Map legend · מקרא המפה", ":focus-visible", "prefers-reduced-motion",
        "@media (max-width: 640px)", "min-height: 44px", "font-size: 16px",
        # Tiny-tap-target fixes (390px sweep 2026-12-31): help icons, slider
        # value boxes, number fields, toggle inputs, map zoom buttons.
        '[data-testid="stTooltipIcon"] button', "min-width: 32px",
        '[data-testid="stSlider"] input', "min-height: 28px",
        '[data-testid="stNumberInputField"]',
        '[data-testid="stCheckbox"] input', ".mapboxgl-ctrl-group button",
        'st.query_params.get("flight", "")',
    ):
        assert phrase in app, phrase


def test_trust_strip_credits_adsb_lol_under_odbl_with_a_link():
    """Slice 3: the licence fragment (ops/licences/frag-aircraft.md, section 1)
    confirms adsb.lol is ODbL 1.0 and prescribes the Credit sentence; the other
    feeds carry no licence claim because none is confirmed."""
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 1, None, False, 250)
    assert "Contains information from <a href='https://adsb.lol'>adsb.lol</a>" in out
    assert "which is made available here under the " in out
    assert (
        "<a href='https://opendatacommons.org/licenses/odbl/1-0/'>Open Database License "
        "(ODbL)</a>"
    ) in out
    assert "No licence is claimed here for those three." in out
    assert "<span lang='he' dir='rtl'>קרדיט</span>" in out  # Hebrew credit label stays marked
    # Stale sentence still comes after the credit, never replacing it.
    stale = trust.trust_strip_html(
        NOW, NOW.timestamp() - 600, "2026-12-28T14:00:00+00:00", True, 250
    )
    assert stale.index("Contains information from") < stale.index("last good copy")


def test_about_adsb_lol_odbl_and_adsbdb_route_restriction():
    text = trust.about_markdown()
    assert "[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/)" in text
    assert "state ODbL 1.0" in text
    assert "may not be copied, published or incorporated into other " in text
    # The unconfirmed feeds stay without a licence claim.
    assert "No licence is claimed here for the other feeds" in text


def test_degraded_line_paused_does_not_promise_automatic_retry():
    """Slice 1: retry is promised only when the fragment really reruns."""
    running = trust.degraded_line(NOW, 0, False, None)
    assert "This page retries automatically;" in running
    paused = trust.degraded_line(NOW, 0, False, None, paused=True)
    assert "retries automatically" not in paused
    assert "Automatic retry is paused while Pause updates is on" in paused
    assert "last good copy, not current" in paused
    assert "השידור החי מושהה" in paused


def test_app_passes_paused_to_the_degraded_line():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert "adsb.quota_wait_seconds(), show_world, world_at, paused" in app
