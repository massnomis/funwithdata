"""Menus are grouped into plain-language categories; no page is lost."""

import ast
from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def _sections(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SECTIONS":
            return ast.literal_eval(node.value)
    raise AssertionError(f"no SECTIONS in {path}")


def test_buses_pages_are_grouped_and_complete():
    sections = _sections(APP / "app.py")
    assert list(sections) == ["", "Plan a trip", "Explore the network", "Data tools"]
    grouped = [path for paths in sections.values() for path in paths]
    assert sorted(grouped) == sorted(
        ["home", "lines", "transfer", "planner", "race", "busy-corridors", "corridors",
         "stations", "delays",
         "data", "api"]
    )
    assert len(grouped) == len(set(grouped))


def test_supermarkets_has_no_more_bucket_and_keeps_every_page():
    sections = _sections(APP.parent / "supermarkets" / "app.py")
    assert "More" not in sections
    grouped = [key for keys in sections.values() for key in keys]
    assert sorted(grouped) == sorted(
        [
            "overview", "prices", "basket", "deals", "stores", "season", "exotic",
            "meat", "wholesale", "popular", "index", "chains", "who", "history", "pipeline",
        ]
    )


def test_default_page_empty_url_path_maps_to_home():
    # Streamlit serves the default page at the root and reports its
    # url_path as "", not "home". Grouping by raw url_path therefore lost
    # the live map and tripped the completeness assert on every session
    # (live 2026-12-28). The grouping must normalise "" back to "home".
    source = (APP / "app.py").read_text(encoding="utf-8")
    assert 'return page.url_path or "home"' in source
    assert "by_path = {_path(page): page for page in pages}" in source


def test_mobile_menu_marks_the_current_page():
    source = (APP / "ui_components.py").read_text(encoding="utf-8")
    assert "you_are_here" in source  # label text lives in i18n now
    assert "def mobile_menu(sections: dict, current" in source


def test_plan_a_trip_leads_with_planner_race_and_busy_corridors():
    # Planner prominence: the three trip-planning pages come first in
    # "Plan a trip", in that order; Transfer follows them.
    sections = _sections(APP / "app.py")
    assert sections["Plan a trip"][:3] == ["planner", "race", "busy-corridors"]
    assert sections["Plan a trip"][3:] == ["transfer"]
    # The whole-network page keeps its own place and address.
    assert sections["Explore the network"] == ["corridors", "stations", "delays"]
