# Sky over Israel owner fleets: sparse coverage is disclosed, the
# no-owner group is collapsed by default and never ranked as a fleet.
# Static contract over the page, like test_hex_link.py; no network.

from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
FLEETS = HTML[HTML.index("function renderFleets()") : HTML.index("function renderAll(d)")]


def test_coverage_disclosed_whenever_any_owner_is_missing():
    # Not only when owners are mostly missing: any gap is disclosed,
    # with the known count, the total and the share.
    assert "note.hidden = unknown === 0;" in FLEETS
    assert "Owner coverage is partial." in FLEETS
    assert "Owners are mostly missing." in FLEETS  # hollow wording kept
    assert "Owner known for ${N.format(known)} of ${N.format(totalReg)} registrations (${knownPct}%)" in FLEETS
    assert "have no owner loaded; they are collapsed below and are not a fleet or a ranking" in FLEETS
    assert "const knownPct = totalReg > 0 ? Math.round(known / totalReg * 100) : 0;" in FLEETS


def test_unknown_group_collapsed_by_default_with_toggle():
    assert "fleetsShowUnknown: false" in HTML
    assert 'id="fleets-unknown-toggle"' in HTML
    assert 'aria-expanded="false"' in HTML
    assert "Show aircraft with no owner loaded" in HTML
    # Hidden unless the visitor expands it or explicitly filters to it.
    assert "const showUnknown = kind === 'unknown' || S.fleetsShowUnknown;" in FLEETS
    assert "(showUnknown || f.kind !== 'unknown')" in FLEETS
    assert "toggle.hidden = unknown === 0 || kind === 'unknown';" in FLEETS
    assert "toggle.setAttribute('aria-expanded', S.fleetsShowUnknown ? 'true' : 'false');" in FLEETS
    assert "S.fleetsShowUnknown = !S.fleetsShowUnknown; renderFleets();" in HTML


def test_unknown_is_never_ranked_and_count_names_named_fleets():
    # Pinned last under every sort; the count line counts named fleets
    # and repeats the owner-coverage share.
    assert "rows.sort((a, b) => (a.kind === 'unknown') - (b.kind === 'unknown'));" in FLEETS
    assert "const named = d.fleets.filter(f => f.kind !== 'unknown').length;" in FLEETS
    assert "${named} named fleets" in FLEETS
    assert "owner known for ${knownPct}%" in FLEETS
    assert "of ${d.fleets.length} fleets" not in FLEETS  # unknown is not a fleet


def test_collapsed_selection_and_empty_state_are_honest():
    # Selecting the unknown group then collapsing it hides its detail.
    assert "f.key === S.fleetSel && (showUnknown || f.kind !== 'unknown')" in FLEETS
    assert "No named fleet matches that filter. Aircraft with no owner loaded are collapsed above." in FLEETS
    # Register-not-loaded state hides the toggle as well as the note.
    assert "if (toggle0) toggle0.hidden = true;" in FLEETS


def test_hex_deep_link_from_fixwave9_is_kept():
    # This slice is based on the queued ?hex= deep link; both ship.
    assert "get('hex')" in HTML
    assert "Copy link to this plane" in HTML
    assert "function checkLinkedPlane(d)" in HTML
