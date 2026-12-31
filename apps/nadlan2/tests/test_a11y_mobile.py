"""Static accessibility / Hebrew-RTL / phone-layout checks for nadlan2.

These read the shipped HTML/CSS/JS only: no browser, no live APIs. They
guard the defects fixed in the a11y+mobile pass (tap targets, focus,
lang/dir on Hebrew, solid shading, phone overflow guards) so a later
edit cannot silently reintroduce them. They do not prove real-phone
tap feel or screen-reader behaviour.
"""

import re
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
CSS = (SITE / "assets" / "site.css").read_text(encoding="utf-8")
JS = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
HTML = (SITE / "index.html").read_text(encoding="utf-8")


def _rule(selector):
    """Declarations of the last rule whose selector list contains selector."""
    bodies = []
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", CSS):
        if selector in [s.strip() for s in selectors.split(",")]:
            bodies.append(body)
    return ";".join(bodies)


def _min_height(selector):
    m = re.search(r"min-height:\s*(\d+)px", _rule(selector))
    return int(m.group(1)) if m else None


def test_tap_targets_are_at_least_44px():
    for selector in [
        ".skip", ".brand", "nav a", ".btn", ".chip", ".exp-controls .chip",
        ".exp-tools .btn", ".suggest button", ".exp-check", "details summary",
        "th button", ".exp-pick", "ol.top-list a", ".foot a", ".crumbs a",
        ".find input", "select", 'input[type="search"]',
    ]:
        assert (_min_height(selector) or 0) >= 44, selector
    assert "width: 44px; height: 44px" in _rule(".maplibregl-ctrl-group button")
    assert (_min_height("#exp-close") or 0) >= 44 or "min-width: 44px" in CSS


def test_no_inline_style_shrinks_a_chip_below_a_tap_target():
    assert 'data-hood="${esc(f.properties.id)}" style=' not in JS
    assert "padding:4px 0" not in JS


def test_focus_is_visible_everywhere_including_accent_surfaces():
    assert ":focus-visible" in CSS and "outline: 3px solid var(--accent)" in CSS
    for selector in [".btn:focus-visible", "nav a[aria-current=\"page\"]:focus-visible",
                     ".chip[aria-pressed=\"true\"]:focus-visible",
                     ".exp-pick:focus-visible", "th button:focus-visible"]:
        assert selector in CSS, selector


def test_skip_link_and_landmarks():
    assert 'class="skip" href="#main"' in HTML
    assert '<main id="main" tabindex="-1">' in HTML
    assert '<nav aria-label="Main" data-i18n-aria="nav.main" id="main-nav">' in HTML
    assert 'aria-expanded="false"' in HTML and 'aria-controls="main-nav"' in HTML
    # plain menu categories, Hot streets name kept
    for label in ["Explore", "Tools", "About &amp; data", "Hot streets"]:
        assert label in HTML, label


def test_all_town_rankings_link_has_its_own_44px_target():
    """GCP-VM 390px sweep 20261231T121001Z: the home-page "All town rankings"
    link was a bare inline link (~20px tall). It now carries its own class
    with a 44px minimum height, in both languages (same markup)."""
    assert 'class="rankings-all" href="#/rankings?sort=ppm_desc"' in JS
    body = _rule(".rankings-all")
    assert "min-height: 44px" in body, body
    assert "display: inline-flex" in body, body
    # both language strings still render inside that same link
    assert '"home.allRankings"' in JS


def test_checkbox_tap_targets_are_at_least_24px():
    """Sweep 20261231T121001Z: the explorer "on" checkbox measured under 24px."""
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", CSS)
    bodies = [b for sel, b in rules
              if 'input[type="checkbox"]' in [s.strip() for s in sel.split(",")]]
    assert bodies, "no global checkbox rule"
    for b in bodies:
        for prop in ("width", "height"):
            m = re.search(prop + r":\s*(\d+)px", b)
            assert m and int(m.group(1)) >= 24, (b, prop)


def test_every_bdi_hebrew_name_carries_lang_and_dir():
    assert '<bdi dir="rtl">' not in JS  # bdi without lang mispronounces in screen readers
    assert JS.count('<bdi lang="he" dir="rtl">') >= 12
    assert 'lang="he" dir="rtl"' in JS


def test_hebrew_adjustment_labels_go_through_dictionary():
    # Phase 3: adjustment labels are dictionary values; the English
    # value keeps its Hebrew gloss span, the Hebrew value is plain.
    assert '["adjFloor", "an.adj.floor"]' in JS
    assert '"an.adj.floor": "התאמת קומה, %"' in JS
    assert "Floor · קומה" not in JS


def test_layer_toggle_is_pressed_buttons_not_a_broken_radiogroup():
    assert 'role="radiogroup"' not in JS
    assert 'role="radio"' not in JS
    assert 'aria-pressed="false" data-layer=' in JS
    assert '.exp [data-layer][aria-pressed="true"]' in CSS


def test_search_failure_is_announced_not_alerted():
    assert "alert(" not in JS
    assert 'id="find-status" role="status"' in HTML
    assert 'id="hero-status" role="status"' in JS
    assert 'enterkeyhint="search"' in HTML and 'enterkeyhint="search"' in JS


def test_scrollable_tables_are_keyboard_reachable():
    assert "labelScrollableTables" in JS
    assert 'el.setAttribute("aria-label", tr("common.scrollableTable"))' in JS
    assert '"common.scrollableTable": "Scrollable table"' in JS
    assert "overscroll-behavior-x: contain" in CSS


def test_reduced_motion_covers_css_and_map_flights():
    assert "@media (prefers-reduced-motion: reduce)" in CSS
    assert 'matchMedia("(prefers-reduced-motion: reduce)")' in JS
    assert "duration: MOTION_MS ?? 600" in JS
    assert not re.search(r"duration: [67]00(?!\d)", JS.replace("MOTION_MS ?? ", "MOTION_MS ?? X"))


def test_phone_map_does_not_trap_one_finger_scroll():
    assert "cooperativeGestures" in JS
    assert '"(pointer: coarse)"' in JS


def test_phone_layout_overflow_guards():
    assert "@media (max-width: 480px)" in CSS
    assert "width: calc(100% - 32px)" in CSS
    assert "minmax(min(190px, 100%), 1fr)" in CSS
    assert "flex: 1 1 min(260px, 100%)" in CSS
    assert ".table-wrap { max-width: 100%" in CSS
    # phone maps shorter than the old 62vh/min-380px trap
    assert "height: 55vh; min-height: 320px" in CSS


def _luminance(hex_colour):
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    rgb = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_muted_text_meets_aa_on_every_surface_it_sits_on():
    muted = re.search(r"--muted:\s*(#[0-9a-f]{6})", CSS).group(1)
    for surface in ["#121311", "#1b1d1a", "#1d3b3a", "#3a2e16"]:  # paper, card, accent-soft, warn-soft
        assert _contrast(muted, surface) >= 4.5, (muted, surface)


def test_solid_green_to_red_no_half_shading():
    assert "const SOLID_OPACITY = 1;" in JS
    assert '"fill-opacity": SOLID_OPACITY' in JS
    assert not re.search(r'"fill-opacity":\s*0\.\d', JS)
    assert "linear-gradient(90deg, #0f7a45" in CSS  # green -> red ramp kept
    assert "#d63b3b" in CSS
