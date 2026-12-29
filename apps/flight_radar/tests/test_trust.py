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
    for part in ("<b>Source:</b>", "<b>Updated / data as of:</b>", "<b>Coverage:</b>", "<b>Caveat:</b>"):
        assert part in out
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
    assert "<b>Stale:</b>" in out and "last good copy" in out


def test_world_off_leaves_the_snapshot_out():
    out = trust.trust_strip_html(NOW, NOW.timestamp() - 1, None, False, 250)
    assert "worldwide snapshot" not in out.split("Updated / data as of:")[1].split("<b>Coverage")[0]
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
