"""Per-plane ?hex= deep link and copy-link on Sky over Israel."""

from pathlib import Path

HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


def test_hex_param_is_parsed_and_validated():
    assert "get('hex')" in HTML
    assert r"const HEX_RE = /^[0-9a-f]{6}$/;" in HTML
    assert "is not a valid aircraft code" in HTML
    # The older ?plane= search link keeps working beside it.
    assert "get('plane')" in HTML and "url.searchParams.set('plane', v)" in HTML


def test_linked_plane_focuses_when_present_and_is_honest_when_absent():
    assert "function checkLinkedPlane(d)" in HTML
    assert "checkLinkedPlane(d);" in HTML  # checked on every render
    assert "Showing the linked plane" in HTML
    assert "is not in the Israel area right now" in HTML
    assert "It will be shown here if it appears" in HTML
    assert "Waiting for the aircraft feed to look for the linked plane" in HTML
    # Shown once only; the watch does not re-fly the map every poll.
    assert "if (!S.linkHex || S.linkShown) return;" in HTML


def test_selecting_a_plane_puts_its_hex_in_the_address_bar():
    assert "function setHexParam(hex)" in HTML
    assert "url.searchParams.set('hex', hex)" in HTML
    assert "history.replaceState(null, '', url)" in HTML
    # Row/card focus, marker tap and Follow all record the selection.
    assert HTML.count("setHexParam(hex);") >= 2
    assert "m.on('popupopen', () => setHexParam(p.hex));" in HTML
    # Typing a new search supersedes the linked plane.
    assert "url.searchParams.delete('hex');" in HTML


def test_copy_link_button_in_popup_and_find_card():
    assert HTML.count("Copy link to this plane") == 2
    assert HTML.count('data-share-hex="${esc(p.hex)}"') == 2
    assert "const planeLink = hex => location.origin + location.pathname + '?hex=' + hex;" in HTML
    assert "navigator.clipboard.writeText(link)" in HTML
    assert "'Link copied: ' + link" in HTML
    assert "'Copy this link: ' + link" in HTML  # clipboard-refused fallback
    # The share handler runs before the row-focus handler.
    assert HTML.index("[data-share-hex]") < HTML.index("[data-follow]")
