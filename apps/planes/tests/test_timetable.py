import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import timetable  # noqa: E402

NOW = datetime(2026, 12, 8, 10, 0)


def rec(op, num, ad, sched, exp=None, status="ON TIME", city="LONDON"):
    return {
        "CHOPER": op,
        "CHFLTN": num,
        "CHAORD": ad,
        "CHSTOL": sched,
        "CHPTOL": exp,
        "CHLOC1": "LHR",
        "CHLOC1T": city,
        "CHLOC1D": "LONDON - HEATHROW",
        "CHTERM": 3,
        "CHRMINE": status,
        "CHOPERD": "EL AL",
    }


def legs():
    return timetable.parse(
        [
            rec("LY", "0001", "A", "2026-12-08T09:30:00", "2026-12-08T09:50:00", "LANDED"),
            rec("LY", "0001", "D", "2026-12-08T14:00:00", "2026-12-08T14:00:00"),
            rec("6H", "512", "A", "2026-12-08T11:00:00", "2026-12-08T10:40:00", "ON TIME", "PARIS"),
            rec("LY", "9999", "A", "2026-12-01T09:00:00", "2026-12-01T09:00:00"),
            rec("LY", "7777", "A", "bad-date", None),  # skipped
        ]
    )


def test_split_callsign():
    assert timetable.split_callsign("ELY1234") == ("LY", "1234")
    assert timetable.split_callsign("LY0001") == ("LY", "1")
    assert timetable.split_callsign("ISR512") == ("6H", "512")
    assert timetable.split_callsign("HFA704") == ("E2", "704")
    assert timetable.split_callsign("ERO123") == ("2U", "123")
    assert timetable.split_callsign("BBG456") == ("BZ", "456")
    assert timetable.split_callsign("N12345") is None
    assert timetable.split_callsign("DE") is None
    assert timetable.split_callsign("") is None


def test_final_means_the_time_is_confirmed():
    assert timetable.status_text("FINAL") == "Time confirmed"
    assert timetable.status_text("NOT FINAL") == "Time not confirmed"
    assert timetable.status_text("LANDED") == "Landed"
    parsed = timetable.parse([rec("E2", "704", "D", "2026-12-08T10:05:00", status="FINAL")])
    assert parsed[0]["status"] == "Time confirmed"
    assert timetable.match("HFA704", parsed, NOW)["number"] == "704"


def test_parse_skips_bad_dates():
    assert len(legs()) == 4


def test_match_nearest_within_window():
    leg = timetable.match("ELY1", legs(), NOW)
    assert leg["direction"] == "A" and leg["status"] == "Landed"
    assert timetable.match("ELY9999", legs(), NOW) is None
    assert timetable.match("N12345", legs(), NOW) is None


def test_delay():
    assert timetable.delay_minutes(timetable.match("ISR512", legs(), NOW)) == -20
    assert timetable.delay_minutes({"scheduled": NOW, "expected": None}) is None


def test_board_window_sorted():
    b = timetable.board(legs(), NOW)
    assert [leg["number"] for leg in b] == ["1", "512", "1"]


def test_summary_matches_israeli_planes_only():
    planes = [
        {"flight": "ELY1", "israeli": True, "phase": "Inbound TLV"},
        {"flight": "BAW1", "israeli": False, "phase": "Enroute"},
    ]
    s = timetable.summary(planes, legs(), NOW, None)
    assert s["connected"] and [r["flight"] for r in s["matched"]] == ["ELY1"]
    assert s["matched"][0]["phase"] == "Inbound TLV"
    assert len(s["board"]) == 3


def test_summary_unreachable():
    s = timetable.summary([], None, NOW, "URLError: down")
    assert s["connected"] is False and s["error"] == "URLError: down"
