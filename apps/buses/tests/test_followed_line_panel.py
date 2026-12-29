"""Followed-line panel on the Live map: route ends + reporting state.

Fake rows only; no live feed. The panel sits under the headline when a line
is followed, so a visitor who picks a line sees where it runs and whether
its vehicles are reporting, without leaving the first screen.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_processor import LiveAgeStats, followed_line_lines  # noqa: E402

BUSES = Path(__file__).resolve().parents[1]


def _buses(pairs, service="Bus", operator="Dan"):
    return pd.DataFrame(
        {
            "from_label": [a for a, _ in pairs],
            "to_label": [b for _, b in pairs],
            "service": [service] * len(pairs),
            "operator": [operator] * len(pairs),
        }
    )


def test_ends_collapse_both_directions_to_one_pair():
    buses = _buses(
        [("Central Station", "University"), ("University", "Central Station"),
         ("Central Station", "University")]
    )
    ends, _ = followed_line_lines(buses, LiveAgeStats(3, 0, 0, 60.0, 20.0))
    assert ends == "Route ends on the road now: Central Station ↔ University."


def test_many_variants_are_capped_with_a_count():
    buses = _buses([(f"A{i}", f"B{i}") for i in range(5)])
    ends, _ = followed_line_lines(buses, LiveAgeStats(5, 0, 0, 60.0, 20.0))
    assert "(+2 more end pairs)" in ends
    assert "A3" not in ends


def test_missing_ends_say_so_and_point_at_the_stop_list():
    buses = _buses([("", ""), (None, "University")])
    ends, _ = followed_line_lines(buses, LiveAgeStats(1, 0, 0, 60.0, 20.0))
    assert "not in the live feed" in ends
    assert "every stop" in ends


def test_reporting_splits_active_tail_and_older_with_newest_age():
    buses = _buses([("A", "B")] * 9)
    _, reporting = followed_line_lines(buses, LiveAgeStats(6, 2, 1, 90.0, 42.0))
    assert reporting == (
        "Reporting now: 6 buses heard from in the last 5 min · "
        "2 not heard from for 5–10 min · 1 not heard from for over 10 min · "
        "newest report 42 s ago."
    )


def test_quiet_line_reads_as_quiet_not_broken():
    buses = _buses([("A", "B")] * 2)
    _, reporting = followed_line_lines(buses, LiveAgeStats(0, 0, 2, None, 1500.0))
    assert "no buses heard from in the last 5 min" in reporting
    assert "newest report 25 min ago" in reporting


def test_panel_is_rendered_under_the_followed_headline():
    src = (BUSES / "modes" / "live_traffic.py").read_text()
    assert "followed_line_lines(line_buses, headline)" in src
    # Above the map, in the headline column, not buried under it.
    assert src.index("followed_line_lines(line_buses") < src.index("# ---- Map and figures")


def test_banner_says_which_site_is_main_and_what_this_one_is_for():
    src = (BUSES / "i18n.py").read_text()  # banner wording lives in i18n
    assert "is the main everyday" in src
    assert "deeper explorer stays for lines, transfers, corridors" in src
