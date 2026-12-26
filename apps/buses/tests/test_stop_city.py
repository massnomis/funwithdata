"""Railway stations ship with blank stop_desc (no city) in the GTFS feed.

_read_stops must fill a clear nearest city within 400 m, and leave a station
blank when the nearest neighbours straddle a municipal border or are far.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gtfs_timetable import _read_stops  # noqa: E402

HEADER = "stop_id,stop_code,stop_name,stop_desc,stop_lat,stop_lon\n"


def _stops(tmp_path, rows):
    p = tmp_path / "stops.txt"
    p.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return _read_stops(str(p)).set_index("stop_id")["city"].to_dict()


def test_station_gets_clear_nearest_city(tmp_path):
    cities = _stops(
        tmp_path,
        [
            "1,100,תחנת רכבת,,32.0000,34.8000",
            "2,101,רחוב א,עיר: תל אביב - יפו,32.0010,34.8000",  # ~110 m
            "3,102,רחוב ב,עיר: תל אביב - יפו רציף: 1,32.0020,34.8000",
        ],
    )
    assert cities[1] == "תל אביב - יפו"
    assert cities[2] == "תל אביב - יפו"


def test_border_station_stays_blank(tmp_path):
    cities = _stops(
        tmp_path,
        [
            "1,100,תחנת רכבת,,32.0000,34.8000",
            "2,101,רחוב א,עיר: עיר א,32.0010,34.8000",  # ~110 m north
            "3,102,רחוב ב,עיר: עיר ב,31.9988,34.8000",  # ~130 m south: rival
        ],
    )
    assert cities[1] == ""


def test_far_station_stays_blank(tmp_path):
    cities = _stops(
        tmp_path,
        [
            "1,100,תחנת רכבת,,32.0000,34.8000",
            "2,101,רחוב א,עיר: עיר א,32.0100,34.8000",  # ~1.1 km
        ],
    )
    assert cities[1] == ""


def test_rival_beyond_400m_across_cell_boundary_stays_blank(tmp_path):
    # Best city 350 m west, rival 500 m east (500 <= 1.5*350): ambiguous.
    # Regression: rival search must cover up to 600 m, not just 400 m.
    cities = _stops(
        tmp_path,
        [
            "1,100,תחנת רכבת,,32.0000,34.8033362",
            "2,101,רחוב א,עיר: עיר א,32.0000,34.7996287",
            "3,102,רחוב ב,עיר: עיר ב,32.0000,34.8086325",
        ],
    )
    assert cities[1] == ""
