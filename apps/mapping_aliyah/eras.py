"""Founding eras and their map colours.

Eras follow the conventional periods of Jewish immigration (the aliyot) and
the main turning points after 1948. CBS gives a founding year, not a date, so
1948 sits wholly in the statehood era.

The colours are one blue ramp on a dark basemap, brightest for the oldest era,
so older places glow and newer ones sink into the page. Places with no recorded founding year are neutral grey.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Era:
    label: str
    first: int | None  # inclusive; None means open-ended
    last: int | None  # inclusive; None means open-ended
    hex: str


ERAS: tuple[Era, ...] = (
    Era("Before 1882 (Old Yishuv)", None, 1881, "#d6e9ff"),
    Era("1882–1903 First Aliyah", 1882, 1903, "#b9d8ff"),
    Era("1904–1918 Second Aliyah and WWI", 1904, 1918, "#9cc8ff"),
    Era("1919–1923 Third Aliyah", 1919, 1923, "#80b8fb"),
    Era("1924–1928 Fourth Aliyah", 1924, 1928, "#68a8f6"),
    Era("1929–1939 Fifth Aliyah", 1929, 1939, "#5199f0"),
    Era("1940–1947 WWII and Aliyah Bet", 1940, 1947, "#3f8be8"),
    Era("1948–1951 Statehood and mass immigration", 1948, 1951, "#337ddf"),
    Era("1952–1966", 1952, 1966, "#2b70d2"),
    Era("1967 onward", 1967, None, "#2a64c0"),
)

UNDATED = Era("Year not recorded", None, None, "#8a8a8a")  # solid grey: no data


def era_for(year: int | None) -> Era:
    """The era a founding year falls in; UNDATED when there is no year."""
    if year is None:
        return UNDATED
    for era in ERAS:
        if (era.first is None or year >= era.first) and (era.last is None or year <= era.last):
            return era
    return UNDATED  # unreachable: the eras cover every year


def rgb(hex_colour: str) -> list[int]:
    """'#1757ac' -> [23, 87, 172]."""
    h = hex_colour.lstrip("#")
    return [int(h[i : i + 2], 16) for i in (0, 2, 4)]
