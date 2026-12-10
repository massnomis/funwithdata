import numpy as np
import pandas as pd
from unusual import detect_late_starts, detect_long_stops, detect_off_route

T0 = pd.Timestamp("2026-12-10T10:00:00Z")
LAT, LON = 32.08, 34.78
M_LAT = 1 / 110_574.0  # one metre north, in degrees


def pings(rows):
    """rows: (minute, metres north of the start, distance from journey start, ride, vehicle)."""
    df = pd.DataFrame(
        [
            {
                "recorded_at_time": T0 + pd.Timedelta(minutes=m),
                "lat": LAT + north * M_LAT,
                "lon": LON,
                "distance_from_journey_start": dist,
                "siri_ride__id": ride,
                "siri_ride__scheduled_start_time": "2026-12-10T10:02:00+00:00",
                "siri_ride__vehicle_ref": vehicle,
                "vehicle": vehicle,
                "siri_route__line_ref": 960,
            }
            for m, north, dist, ride, vehicle in rows
        ]
    )
    return df


def test_left_late_is_judged_by_departure_not_first_report():
    # Reports from the first stop before its 10:02 start, leaves at 10:11.
    rows = [(m, 0, 0, 1, "A") for m in range(0, 10)] + [
        (11, 400, 400, 1, "A"),
        (12, 900, 900, 1, "A"),
    ]
    found = detect_late_starts(pings(rows), T0 - pd.Timedelta(minutes=1))
    assert len(found) == 1
    assert found[0].description == "Left its first stop 7 min late"
    assert found[0].severity == "warning"


def test_on_time_departure_is_not_flagged():
    rows = [(m, 0, 0, 1, "A") for m in range(0, 3)] + [
        (m, 500 * m, 500 * m, 1, "A") for m in range(4, 12)
    ]
    assert detect_late_starts(pings(rows), T0 - pd.Timedelta(minutes=1)) == []


def test_still_at_first_stop_long_after_its_start():
    rows = [(m, 0, 0, 1, "A") for m in range(0, 25)]
    found = detect_late_starts(pings(rows), T0 - pd.Timedelta(minutes=1))
    assert len(found) == 1 and found[0].description.startswith("Still at its first stop 22 min")
    assert found[0].severity == "critical"


def test_moving_bus_with_a_stuck_distance_is_not_late():
    # The feed says 0 m from the start while the bus drives 2 km: don't trust it.
    rows = [(m, 200 * m, 0, 1, "A") for m in range(0, 20)]
    assert detect_late_starts(pings(rows), T0 - pd.Timedelta(minutes=1)) == []


def test_long_stop_mid_route_but_not_at_first_stop():
    driving = [(m, 600 * m, 600 * m, 1, "A") for m in range(0, 5)]
    standing = [(m, 2400 + (m % 2) * 20, 2400, 1, "A") for m in range(5, 20)]
    found = detect_long_stops(pings(driving + standing))
    assert len(found) == 1 and found[0].description.startswith("Stood 15 min in one place")
    layover = [(m, 0, 0, 2, "B") for m in range(0, 20)]
    assert detect_long_stops(pings(layover)) == []


class LineShape:
    """A straight north-south route through the start, 10 km long."""

    def has(self, line_ref):
        return True

    def distance_km(self, line_ref, lat, lon):
        return abs(lon - LON) * 111_320 * np.cos(np.radians(lat)) / 1000

    def length_m(self, line_ref):
        return 10_000.0


def test_long_stop_at_the_last_stop_is_the_end_of_the_ride():
    rows = [(m, 9900, 9900, 1, "A") for m in range(0, 20)]
    assert detect_long_stops(pings(rows), LineShape()) == []


def test_off_route_after_being_on_it():
    df = pings([(m, 500 * m, 500 * m, 1, "A") for m in range(0, 12)])
    east = 300 / (111_320 * np.cos(np.radians(LAT)))
    df.loc[df.index[-3:], "lon"] = LON + east
    found = detect_off_route(df, LineShape(), now=T0 + pd.Timedelta(minutes=12))
    assert len(found) == 1 and found[0].type_name == "off_route"
