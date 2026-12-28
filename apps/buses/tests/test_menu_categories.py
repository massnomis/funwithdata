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
        ["home", "lines", "transfer", "planner", "corridors", "stations", "delays", "data", "api"]
    )
    assert len(grouped) == len(set(grouped))


def test_supermarkets_has_no_more_bucket_and_keeps_every_page():
    sections = _sections(APP.parent / "supermarkets" / "app.py")
    assert "More" not in sections
    grouped = [key for keys in sections.values() for key in keys]
    assert sorted(grouped) == sorted(
        [
            "overview", "prices", "basket", "deals", "stores", "season", "exotic",
            "meat", "wholesale", "index", "chains", "who", "history", "pipeline",
        ]
    )


def test_mobile_menu_marks_the_current_page():
    source = (APP / "ui_components.py").read_text(encoding="utf-8")
    assert "you are here" in source
    assert "def mobile_menu(sections: dict, current)" in source
