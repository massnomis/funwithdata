"""Israeli public holidays for the planner's notes.

The GTFS feed has no holiday schedules (there is no calendar_dates.txt), so on a holiday
the timetable shows whatever the regular days say. The planner says so instead of guessing."""

from __future__ import annotations

import datetime as dt
import functools

import holidays


@functools.lru_cache(maxsize=16)
def _calendar(year: int) -> holidays.HolidayBase:
    # Named in English whatever the machine's own language, like the rest of the page.
    return holidays.Israel(years=[year], language="en_US")


def holiday_name(day: dt.date | str) -> str | None:
    """The public holiday on this day (in English), or None."""
    d = dt.date.fromisoformat(day) if isinstance(day, str) else day
    return _calendar(d.year).get(d)
