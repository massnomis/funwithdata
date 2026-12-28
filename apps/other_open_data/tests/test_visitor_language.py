"""other_open_data: visitor pages carry no internal scoring/roadmap language.

The overview is the first screen a visitor sees. It must describe what each
section is, its source and its caveats -- not how the site was scored, what
might be built next, or where a tab might move.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Phrases that belong in internal notes, never on a visitor page.
INTERNAL = (
    "scored",
    "/10",
    "porting list",
    "Port idea",
    "Suggested home",
    "Effort:",
    "core collector",
    "new vertical",
    "enrichment spike",
    "retry from the PC",
    "say the word",
)


def test_visitor_surfaces_have_no_internal_language():
    for rel in ("app.py", "static/llms.txt", "static/nojs.html"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for phrase in INTERNAL:
            assert phrase not in text, f"{phrase!r} still in {rel}"


def test_tab_rail_has_a_scroll_hint_on_phones():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "mask-image: linear-gradient(to right" in app
    assert "scrollbar-width: thin" in app

