"""Vehicle fields in the in-repo bus map copy: pass-through + page wiring."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402

FULL = {
    "vehicle_plate": "12-345-67",
    "vehicle_year": 2021,
    "vehicle_country": "סין",
    "vehicle_flag": "🇨🇳",
    "vehicle_propulsion": "electric",
    "vehicle_seats": 45,
    "vehicle_accessible": True,
    "vehicle_urban": False,
}


def siri(**kw):
    base = {
        "id": 1,
        "lat": 32.07,
        "lon": 34.78,
        "velocity": 20,
        "recorded_at_time": "2026-12-20T18:00:00+00:00",
        "siri_route__line_ref": 9806,
        "siri_route__operator_ref": 5,
        "siri_ride__vehicle_ref": "100",
        "siri_ride__id": 500,
    }
    base.update(kw)
    return base


class VehicleFields(unittest.TestCase):
    def test_build_buses_passes_vehicle_fields(self):
        bus = server.build_buses([siri(**FULL)], {})[0]
        for field, value in FULL.items():
            self.assertEqual(bus[field], value, field)

    def test_missing_and_bad_vehicle_fields_are_null_bus_kept(self):
        bus = server.build_buses([siri()], {})[0]
        for field in server.VEHICLE_FIELDS:
            self.assertIsNone(bus[field], field)
        bad = server.build_buses(
            [siri(vehicle_year="banana", vehicle_accessible="yes", vehicle_seats=0)],
            {},
        )[0]
        self.assertIsNone(bad["vehicle_year"])
        self.assertIsNone(bad["vehicle_accessible"])
        self.assertIsNone(bad["vehicle_seats"])

    def test_page_has_toggles_localstorage_and_popup_line(self):
        html = (
            Path(__file__).resolve().parent.parent / "public" / "index.html"
        ).read_text(encoding="utf-8")
        for needle in (
            'id="vehicle-details"',
            'id="accessible-only"',
            'id="electric-only"',
            "bus2-vehicle-details",
            "bus2-accessible-only",
            "bus2-electric-only",
            "vehicleLine(p)",
            "matchesVehicle",
            "vehicle_empty",
        ):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
