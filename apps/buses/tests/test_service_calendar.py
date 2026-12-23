import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import datetime as dt  # noqa: E402

from service_calendar import holiday_name  # noqa: E402


def test_known_holidays_have_names():
    assert holiday_name("2026-09-12") == "Rosh Hashanah"
    assert holiday_name(dt.date(2026, 9, 21)) == "Yom Kippur"


def test_an_ordinary_day_has_no_holiday():
    assert holiday_name("2026-12-22") is None
