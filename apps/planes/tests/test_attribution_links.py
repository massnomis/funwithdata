"""Sky over Israel: per-source attribution/terms anchors (fixwave30).

Static contract: the About section names every source with a link and
states terms honestly (only data.gov.il "Other (Open)" and OSM
copyright are named; no licence is claimed for the other feeds), the
footer links every source and jumps to the terms, section jump links
open a collapsed details target, and the already-present category
jump nav, ?hex= deep link and owner-fleets disclosure stay pinned.
"""

from pathlib import Path


def _html():
    return (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


SOURCES = [
    ("adsb.lol", "https://adsb.lol"),
    ("OpenSky Network", "https://opensky-network.org"),
    ("ADS-B Exchange", "https://www.adsbexchange.com"),
    ("airport-data.com", "https://www.airport-data.com"),
    ("adsbdb", "https://www.adsbdb.com"),
    ("data.gov.il", "https://data.gov.il/dataset/3dfc6b2a-bc1d-4770-8d5f-457ce50a73b3"),
    ("OpenStreetMap", "https://www.openstreetmap.org/copyright"),
]


def _about(html):
    start = html.index('id="sec-about"')
    return html[start : html.index("</details>", start)]


def test_about_names_terms_per_source_with_links():
    about = _about(_html())
    assert "<dt>Attribution and terms</dt>" in about
    for name, url in SOURCES:
        assert f'<a href="{url}" rel="noopener">{name}</a>' in about, name


def test_terms_are_honest_no_invented_licence():
    about = _about(_html())
    assert 'licence "Other (Open)"' in about
    assert "No licence is claimed here for the other feeds" in about
    assert "check with the source before reusing it" in about
    for invented in ("CC BY", "ODbL", "MIT licence", "Apache"):
        assert invented not in about


def test_footer_links_every_source_and_jumps_to_terms():
    html = _html()
    footer = html[html.index("<footer>") : html.index("</footer>")]
    for name, url in SOURCES:
        assert f'href="{url}"' in footer, name
    assert '<a href="#sec-about">Sources &amp; terms</a>' in footer


def test_jump_links_open_collapsed_details():
    html = _html()
    assert """document.querySelectorAll('a[href^="#sec-"]')""" in html
    assert "el.tagName === 'DETAILS') el.open = true" in html


def test_existing_jump_nav_stays_pinned():
    html = _html()
    for anchor in ("#sec-live", "#sec-tlv", "#sec-fleets", "#sec-help", "#sec-about"):
        assert f'href="{anchor}"' in html
    assert 'aria-label="Page categories"' in html


def test_queued_sky_slices_stay_pinned():
    html = _html()
    assert "hex" in html and "Copy link" in html  # fixwave9 ?hex= deep link
    assert "Owner coverage is partial" in html  # fixwave27 disclosure
    assert "Owners are mostly missing" in html
