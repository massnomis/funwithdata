"""First-screen visitor choices: canonical sites tappable before the cards.

Static HTML (works with JavaScript off), plain category labels, and no
vague catch-all bucket for a known project.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")
CATALOG = json.loads((ROOT / "sites.json").read_text(encoding="utf-8"))
BY_ID = {s["id"]: s for s in CATALOG["sites"]}

# Job label a stranger would say -> canonical site for that job.
START = [
    ("Live buses", "busmap"),
    ("Cheapest basket", "supermarket2"),
    ("Home sale prices", "nadlan2"),
    ("Planes overhead", "planes"),
    ("When towns began", "mappingaliya"),
    ("Land parcels", "govmap"),
]


def _start_strip():
    return PAGE[PAGE.index('<section class="start"'):PAGE.index("</section>", PAGE.index('<section class="start"'))]


def test_start_strip_is_static_and_before_the_card_list():
    strip = _start_strip()
    # Before the trust/answer text and the JS-built cards, so it is on the
    # first phone screen; static, so it needs no script or fetch.
    assert PAGE.index('<section class="start"') < PAGE.index('<main id="main">')
    assert PAGE.index('<section class="start"') < PAGE.index('<section class="trust"')
    assert "<script" not in strip and "fetch(" not in strip
    assert "Start here" in strip and "pick a job" in strip


def test_start_strip_links_canonical_site_for_each_job():
    strip = _start_strip()
    for job, site_id in START:
        site = BY_ID[site_id]
        assert f'<a href="{site["url"]}" data-i18n="' in strip and f"<b>{job}</b><small>{site['name']}</small></a>" in strip
    # Legacy explorers stay in the cards below, not in the first-screen picks.
    for legacy in ("buses", "supermarkets", "nadlan"):
        assert BY_ID[legacy]["url"] not in strip


def test_skip_link_lands_on_the_choices():
    assert '<a class="skip" href="#start" data-i18n="skip">Skip to sites</a>' in PAGE
    assert 'id="start"' in _start_strip()


def test_plain_category_labels_and_no_vague_bucket():
    for title in ("Buses", "Flights", "Food prices", "Home prices", "Towns & maps"):
        assert f"title: '{title}'" in PAGE
    assert "'More'" not in PAGE and '"More"' not in PAGE
    assert "Other projects" in PAGE  # fallback for a future unplaced site
    assert "Jump to" in PAGE
    # GovMap is placed with towns/maps, with a which-one guide.
    assert "ids: ['mappingaliya', 'govmap']" in PAGE
    assert "GovMap Explorer for land parcels" in PAGE


def test_every_catalog_site_is_placed_in_a_topic():
    topics = PAGE[PAGE.index("const TOPICS"):PAGE.index("const ROLE")]
    placed = set()
    for group in re.findall(r"ids: \[([^\]]+)\]", topics):
        placed.update(re.findall(r"'([^']+)'", group))
    assert placed == set(BY_ID), f"unplaced: {set(BY_ID) - placed}, unknown: {placed - set(BY_ID)}"


def test_start_tiles_are_phone_tappable():
    # Two columns on a phone, each tile a full-size touch target.
    assert ".start-grid{grid-template-columns:repeat(2,minmax(0,1fr))" in PAGE
    assert ".start a{min-height:60px" in PAGE
    assert "min-height:64px" in PAGE
