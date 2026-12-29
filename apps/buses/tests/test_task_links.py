"""Zion Transport first screen: the two everyday visitor tasks are visible
links under the Live map title, not only inside the phone Menu popover."""

from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "modes" / "live_traffic.py").read_text()


def test_find_a_line_and_plan_a_trip_links_exist():
    assert '"Find a line", "/lines"' in SRC
    assert '"Plan a trip", "/planner"' in SRC


def test_task_links_sit_above_the_map_fragment():
    links = SRC.index("Find a line")
    assert links < SRC.index("_live_auto(place, lookback)")
    assert links < SRC.index("_live_manual(place, lookback)")


def test_task_links_are_full_width_tap_targets():
    block = SRC[SRC.index("c_line, c_trip"):SRC.index("areas = [NEAR_ME")]
    assert block.count("link_button") == 2
    assert block.count('width="stretch"') == 2
