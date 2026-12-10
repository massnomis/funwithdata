import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import schedule  # noqa: E402

TZ = ZoneInfo("Asia/Jerusalem")
NOW = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)


def rec(op, num, ad, sched, exp, status="ON TIME", city="LONDON"):
    return {
        "CHOPER": op,
        "CHFLTN": num,
        "CHAORD": ad,
        "CHSTOL": sched,
        "CHPTOL": exp,
        "CHLOC1": "LHR",
        "CHLOC1D": "LONDON - HEATHROW",
        "CHLOC1T": city,
        "CHLOCCT": "UNITED KINGDOM",
        "CHTERM": 3,
        "CHRMINE": status,
        "CHOPERD": "EL AL",
    }


def table():
    return schedule.parse(
        [
            rec("LY", "0001", "A", "2026-12-08T09:30:00", "2026-12-08T09:50:00", "LANDED"),
            rec("LY", "0001", "D", "2026-12-08T14:00:00", "2026-12-08T14:00:00"),
            rec("6H", "512", "A", "2026-12-08T11:00:00", "2026-12-08T10:40:00", "ON TIME", "PARIS"),
            rec(
                "LY", "9999", "A", "2026-12-01T09:00:00", "2026-12-01T09:00:00"
            ),  # far away, not a match
        ]
    )


def test_split_callsign():
    assert schedule.split_callsign("ELY1234") == ("LY", "1234")
    assert schedule.split_callsign("ISR512") == ("6H", "512")
    assert schedule.split_callsign("LY0001") == ("LY", "1")
    assert schedule.split_callsign("N12345") is None
    assert schedule.split_callsign("") is None


def test_parse_shape_and_numbers():
    t = table()
    assert list(t["number"]) == ["1", "1", "512", "9999"]
    assert str(t.loc[0, "scheduled"]) == "2026-12-08 09:30:00"


def test_match_nearest_leg_within_window():
    leg = schedule.match("ELY1", table(), NOW)
    assert leg is not None and leg["direction"] == "A"  # 09:30 is nearer 10:00 than 14:00
    assert schedule.match("ELY9999", table(), NOW) is None  # outside the 12 h window
    assert schedule.match("N12345", table(), NOW) is None


def test_delay_minutes():
    leg = schedule.match("ISR512", table(), NOW)
    assert schedule.delay_minutes(leg) == -20
    assert schedule.delay_minutes({"scheduled": pd.NaT, "expected": pd.NaT}) is None


def test_board_window():
    b = schedule.board(table(), NOW, hours_back=2, hours_ahead=6)
    assert list(b["number"]) == ["1", "512", "1"]  # 09:30, 11:00, 14:00; 9999 is out of the window
    assert (b["scheduled"] >= pd.Timestamp("2026-12-08 08:00")).all()
    assert (b["scheduled"] <= pd.Timestamp("2026-12-08 16:00")).all()


def test_empty_table_is_safe():
    assert schedule.parse([]).empty
    assert schedule.match("ELY1", schedule.parse([]), NOW) is None
    assert schedule.board(schedule.parse([]), NOW).empty
