"""Tests for the pure transforms in server.py. No network: run with
python3 -m unittest discover -s tests -t .
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402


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


def route(line_ref, op_ref, short="161", agency="דן", gid=7, long_name="A<->B-ירושלים-3#"):
    return {
        "id": gid,
        "line_ref": line_ref,
        "operator_ref": op_ref,
        "route_short_name": short,
        "agency_name": agency,
        "route_long_name": long_name,
    }


class SplitRouteName(unittest.TestCase):
    def test_splits_origin_and_destination(self):
        self.assertEqual(server.split_route_name("A<->B-Haifa-3#"), ("A", "B-Haifa"))

    def test_missing_separator_is_empty(self):
        self.assertEqual(server.split_route_name(None), ("", ""))
        self.assertEqual(server.split_route_name("no arrow here"), ("", ""))


class RouteIndex(unittest.TestCase):
    def test_first_variant_wins_and_none_keys_are_skipped(self):
        index = server.build_route_index(
            [
                route(9806, 5, gid=1),
                route(9806, 5, gid=2),
                route(None, 5, gid=3),
            ]
        )
        self.assertEqual(list(index), [(9806, 5)])
        self.assertEqual(index[(9806, 5)]["gtfs_route_id"], 1)
        self.assertEqual(index[(9806, 5)]["line"], "161")
        self.assertEqual(index[(9806, 5)]["operator_name"], "דן")

    def test_operators_are_named_and_sorted(self):
        index = server.build_route_index(
            [route(1, 5, agency="דן"), route(2, 3, agency="אגד"), route(3, 9, agency="")]
        )
        ops = server.build_operators(index)
        self.assertEqual([o["name"] for o in ops], sorted(["דן", "אגד", "Operator 9"]))
        self.assertIn({"ref": "9", "name": "Operator 9"}, ops)


class Buses(unittest.TestCase):
    def test_keeps_newest_report_per_vehicle(self):
        rows = [siri(id=2), siri(id=1, lat=32.5)]  # same vehicle; newest first
        buses = server.build_buses(rows, {})
        self.assertEqual(len(buses), 1)
        self.assertEqual(buses[0]["lat"], 32.07)

    def test_rows_without_vehicle_are_not_collapsed(self):
        rows = [
            siri(siri_ride__vehicle_ref=None, siri_ride__id=None, id=1),
            siri(siri_ride__vehicle_ref=None, siri_ride__id=None, id=2),
        ]
        self.assertEqual(len(server.build_buses(rows, {})), 2)

    def test_drops_points_outside_israel_and_without_coordinates(self):
        rows = [
            siri(lat=None),
            siri(lat=50.0, siri_ride__vehicle_ref="x"),
            siri(lon="nope", siri_ride__vehicle_ref="y"),
        ]
        self.assertEqual(server.build_buses(rows, {}), [])

    def test_names_come_from_the_route_index(self):
        index = server.build_route_index([route(9806, 5)])
        bus = server.build_buses([siri()], index)[0]
        self.assertEqual((bus["line"], bus["operator"], bus["operator_ref"]), ("161", "דן", "5"))

    def test_unknown_route_falls_back_to_reference_numbers(self):
        bus = server.build_buses([siri()], {})[0]
        self.assertEqual((bus["line"], bus["operator"]), ("9806", "Operator 5"))


class Stops(unittest.TestCase):
    def setUp(self):
        self.stops = server.build_stop_index(
            [
                {
                    "id": 1,
                    "name": "דרכי חיים/דרכי שלום",
                    "city": "רכסים",
                    "code": "4315",
                    "lat": 32.75,
                    "lon": 35.09,
                },
                {
                    "id": 2,
                    "name": "דרכי חיים א'",
                    "city": "רכסים",
                    "code": "3762",
                    "lat": 32.75,
                    "lon": 35.09,
                },
                {"id": 3, "name": "Herzl", "city": "Haifa", "code": "9", "lat": 32.8, "lon": 35.0},
                {"id": 4, "name": "no coords", "city": "", "code": "", "lat": None, "lon": None},
            ]
        )

    def test_every_word_must_match(self):
        self.assertEqual([s["id"] for s in server.search_stops(self.stops, "דרכי שלום")], [1])

    def test_case_insensitive_and_matches_code_and_city(self):
        self.assertEqual([s["id"] for s in server.search_stops(self.stops, "herzl")], [3])
        self.assertEqual([s["id"] for s in server.search_stops(self.stops, "4315")], [1])

    def test_empty_query_and_stops_without_coordinates(self):
        self.assertEqual(server.search_stops(self.stops, "   "), [])
        self.assertNotIn(
            4, [s["id"] for s in server.build_stop_index([{"id": 4, "lat": None, "lon": None}])]
        )

    def test_limit(self):
        many = [
            {"id": i, "name": "x", "city": "", "code": "", "lat": 32.0, "lon": 35.0}
            for i in range(40)
        ]
        self.assertEqual(len(server.search_stops(many, "x", limit=5)), 5)


class StopTypeahead(unittest.TestCase):
    """Autocomplete matching: partial, mistyped, English and Arabic queries
    must find Hebrew stops. These fail on the old substring-only search."""

    def setUp(self):
        self.stops = server.build_stop_index(
            [
                {"id": 1, "name": "תחנה מרכזית ירושלים", "city": "ירושלים",
                 "code": "6129", "lat": 31.79, "lon": 35.20},
                {"id": 2, "name": "דיזנגוף/המלך ג'ורג", "city": "תל אביב-יפו",
                 "code": "2134", "lat": 32.07, "lon": 34.77},
                {"id": 3, "name": "הרצל/החלוץ", "city": "חיפה",
                 "code": "4315", "lat": 32.80, "lon": 35.00},
                {"id": 4, "name": "דרכי חיים/דרכי שלום", "city": "רכסים",
                 "code": "3762", "lat": 32.75, "lon": 35.09},
                {"id": 5, "name": "Herzl", "city": "Haifa",
                 "code": "9", "lat": 32.80, "lon": 35.00},
            ]
        )

    def ids(self, query, limit=25):
        return [s["id"] for s in server.search_stops(self.stops, query, limit=limit)]

    def test_hebrew_partial_and_missing_final_letter(self):
        self.assertEqual(self.ids("ירושלי"), [1])
        self.assertEqual(self.ids("חיפ"), [3])
        self.assertEqual(self.ids("דרכי שלומ"), [4])  # regular מ for final ם

    def test_hebrew_typo(self):
        self.assertEqual(self.ids("ירושלם"), [1])  # dropped י

    def test_english_partial_typo_and_transliteration(self):
        self.assertEqual(self.ids("jerus"), [1])       # still typing
        self.assertEqual(self.ids("jerusalm"), [1])    # typo
        self.assertEqual(self.ids("Jerusalem"), [1])
        self.assertEqual(self.ids("tel a"), [2])       # partial place name
        self.assertEqual(self.ids("dizengof"), [2])    # one f, not two
        self.assertEqual(self.ids("haiffa"), [3, 5])   # doubled letter typo
        self.assertEqual(self.ids("central station"), [1])

    def test_english_still_finds_latin_named_stops(self):
        self.assertEqual(self.ids("herzl"), [5, 3])

    def test_arabic_city_names(self):
        self.assertEqual(self.ids("القدس"), [1])
        self.assertEqual(self.ids("تل أبيب"), [2])
        self.assertEqual(self.ids("حيفا"), [3])

    def test_code_prefix_and_no_match(self):
        self.assertEqual(self.ids("431"), [3])
        self.assertEqual(self.ids("xyzqq"), [])
        self.assertEqual(self.ids(""), [])

    def test_exact_beats_fuzzy_in_ranking(self):
        self.assertEqual(self.ids("הרצל")[0], 3)

    def test_suggest_offers_city_then_stops(self):
        out = server.suggest_stops(self.stops, "jerus")
        self.assertEqual(out["query"], "jerus")
        self.assertEqual(out["suggestions"][0]["kind"], "city")
        self.assertEqual(out["suggestions"][0]["name"], "ירושלים")
        self.assertEqual(out["suggestions"][1]["kind"], "stop")
        self.assertEqual(out["suggestions"][1]["id"], 1)

    def test_suggest_full_city_offers_its_stops_not_itself(self):
        out = server.suggest_stops(self.stops, "ירושלים")
        self.assertTrue(all(s["kind"] == "stop" for s in out["suggestions"]))

    def test_suggest_is_capped_and_empty_is_honest(self):
        many = server.build_stop_index(
            [{"id": i, "name": "הרצל", "city": "חיפה", "code": str(i),
              "lat": 32.8, "lon": 35.0} for i in range(40)]
        )
        self.assertLessEqual(len(server.suggest_stops(many, "הרצל", limit=8)["suggestions"]), 8)
        self.assertEqual(server.suggest_stops(self.stops, "xyzqq")["suggestions"], [])
        self.assertEqual(server.suggest_stops(self.stops, "")["suggestions"], [])


class Shape(unittest.TestCase):
    def test_orders_by_sequence_and_drops_points_without_coordinates(self):
        rows = [
            {
                "stop_sequence": 2,
                "gtfs_stop__lat": 32.1,
                "gtfs_stop__lon": 34.8,
                "gtfs_stop__name": "B",
            },
            {
                "stop_sequence": 1,
                "gtfs_stop__lat": 32.0,
                "gtfs_stop__lon": 34.7,
                "gtfs_stop__name": "A",
            },
            {
                "stop_sequence": 3,
                "gtfs_stop__lat": None,
                "gtfs_stop__lon": 34.9,
                "gtfs_stop__name": "X",
            },
        ]
        shape = server.shape_from_ride_stops(99, rows)
        self.assertEqual([s["name"] for s in shape["stops"]], ["A", "B"])
        self.assertEqual(shape["path"], [[34.7, 32.0], [34.8, 32.1]])

    def test_fewer_than_two_stops_is_not_a_shape(self):
        self.assertIsNone(
            server.shape_from_ride_stops(
                1, [{"stop_sequence": 1, "gtfs_stop__lat": 32, "gtfs_stop__lon": 34}]
            )
        )


class Cache(unittest.TestCase):
    def test_loader_runs_once_within_ttl_and_failures_are_not_cached(self):
        cache = server.TTLCache(60)
        calls = []

        def ok():
            calls.append(1)
            return "v"

        self.assertEqual(cache.get("k", ok), "v")
        self.assertEqual(cache.get("k", ok), "v")
        self.assertEqual(len(calls), 1)

        def fail():
            raise server.UpstreamError("down")

        with self.assertRaises(server.UpstreamError):
            cache.get("other", fail)
        self.assertEqual(cache.get("other", ok), "v")


from datetime import UTC, datetime, timedelta  # noqa: E402


class LateAtStart(unittest.TestCase):
    def setUp(self):
        self.sched = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)

    def test_still_at_first_stop_after_scheduled_start_is_late(self):
        self.assertEqual(
            server.late_at_start(50, self.sched, self.sched + timedelta(minutes=12)), 12
        )

    def test_under_the_warning_threshold_is_not_a_delay(self):
        self.assertEqual(server.late_at_start(50, self.sched, self.sched + timedelta(minutes=4)), 0)

    def test_away_from_the_start_is_not_judged(self):
        self.assertEqual(
            server.late_at_start(900, self.sched, self.sched + timedelta(minutes=30)), 0
        )

    def test_implausibly_late_is_a_schedule_mismatch(self):
        self.assertEqual(server.late_at_start(50, self.sched, self.sched + timedelta(hours=5)), 0)

    def test_missing_inputs(self):
        self.assertEqual(server.late_at_start(None, self.sched, self.sched), 0)
        self.assertEqual(server.late_at_start(50, None, self.sched), 0)

    def test_build_buses_reports_delay(self):
        row = siri(
            distance_from_journey_start=40,
            siri_ride__scheduled_start_time="2026-12-20T18:00:00+00:00",
            recorded_at_time="2026-12-20T18:09:00+00:00",
        )
        self.assertEqual(server.build_buses([row], {})[0]["delay_min"], 9)


def trip_row(ride, seq, when, route=10, stop=None):
    return {
        "gtfs_ride_id": ride,
        "stop_sequence": seq,
        "arrival_time": when,
        "departure_time": when,
        "gtfs_ride__gtfs_route_id": route,
        "gtfs_route__route_short_name": "12",
        "gtfs_route__agency_name": "אגד",
        "gtfs_route__line_ref": 1,
        "gtfs_route__operator_ref": 3,
    }


class DirectTrips(unittest.TestCase):
    now = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)

    def test_ride_that_reaches_the_destination_after_the_origin(self):
        origin = [trip_row(1, 5, "2026-12-20T18:10:00+00:00")]
        dest = [trip_row(1, 9, "2026-12-20T18:25:00+00:00")]
        trips = server.plan_direct_trips(origin, dest, self.now)
        self.assertEqual(len(trips), 1)
        self.assertEqual(trips[0]["minutes"], 15)

    def test_ride_going_the_other_way_is_not_a_trip(self):
        origin = [trip_row(1, 9, "2026-12-20T18:10:00+00:00")]
        dest = [trip_row(1, 5, "2026-12-20T18:25:00+00:00")]
        self.assertEqual(server.plan_direct_trips(origin, dest, self.now), [])

    def test_departures_already_gone_are_dropped_and_order_is_soonest_first(self):
        origin = [
            trip_row(1, 1, "2026-12-20T17:50:00+00:00"),
            trip_row(2, 1, "2026-12-20T18:30:00+00:00"),
            trip_row(3, 1, "2026-12-20T18:10:00+00:00"),
        ]
        dest = [
            trip_row(1, 5, "2026-12-20T18:05:00+00:00"),
            trip_row(2, 5, "2026-12-20T18:45:00+00:00"),
            trip_row(3, 5, "2026-12-20T18:25:00+00:00"),
        ]
        trips = server.plan_direct_trips(origin, dest, self.now)
        self.assertEqual([t["ride_id"] for t in trips], [3, 2])

    def test_ride_not_at_destination_is_skipped(self):
        origin = [trip_row(1, 1, "2026-12-20T18:10:00+00:00")]
        self.assertEqual(server.plan_direct_trips(origin, [], self.now), [])


def ping(ride, minutes, dist, lat=32.07, sched="2026-12-20T18:00:00+00:00", vehicle="7"):
    base = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)
    return {
        "siri_ride__id": ride,
        "siri_ride__vehicle_ref": vehicle,
        "siri_ride__scheduled_start_time": sched,
        "recorded_at_time": (base + timedelta(minutes=minutes)).isoformat(),
        "distance_from_journey_start": dist,
        "lat": lat,
        "lon": 34.78,
        "siri_route__line_ref": 9806,
        "siri_route__operator_ref": 5,
        "id": ride * 100 + int(minutes),
    }


class LeftLate(unittest.TestCase):
    now = datetime(2026, 12, 20, 18, 40, tzinfo=UTC)
    window = datetime(2026, 12, 20, 18, 10, tzinfo=UTC)

    def run_rule(self, rows):
        return server.left_late_delays(rows, self.now, self.window)

    def test_left_late_uses_last_waiting_ping(self):
        rows = [ping(1, 12, 0), ping(1, 14, 10), ping(1, 16, 20), ping(1, 18, 900)]
        hit = self.run_rule(rows)["vehicle-7"]
        self.assertEqual((hit["kind"], hit["late_min"]), ("left", 16))

    def test_still_at_start_after_schedule(self):
        rows = [ping(2, 13, 0), ping(2, 16, 5), ping(2, 39, 5)]
        hit = self.run_rule(rows)["vehicle-7"]
        self.assertEqual((hit["kind"], hit["late_min"]), ("still", 39))

    def test_moved_while_waiting_is_not_judged(self):
        rows = [ping(3, 12, 0), ping(3, 14, 0, lat=32.2), ping(3, 16, 50)]
        self.assertEqual(self.run_rule(rows), {})

    def test_on_time_is_not_flagged(self):
        rows = [ping(4, 1, 0), ping(4, 2, 500)]
        self.assertEqual(self.run_rule(rows), {})

    def test_gone_quiet_at_start_is_not_judged(self):
        rows = [ping(5, 12, 0), ping(5, 13, 0)]
        self.assertEqual(self.run_rule(rows), {})


class StopBoard(unittest.TestCase):
    now = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)

    def test_sorted_soonest_first_and_past_departures_dropped(self):
        rows = [
            {
                "gtfs_ride__gtfs_route_id": 2,
                "departure_time": "2026-12-20T18:30:00+00:00",
                "gtfs_route__route_short_name": "2",
                "gtfs_route__route_long_name": "A<->B-x-1#",
            },
            {
                "gtfs_ride__gtfs_route_id": 1,
                "departure_time": "2026-12-20T17:59:00+00:00",
                "gtfs_route__route_short_name": "1",
            },
            {
                "gtfs_ride__gtfs_route_id": 3,
                "departure_time": "2026-12-20T18:05:00+00:00",
                "gtfs_route__route_short_name": "3",
            },
        ]
        board = server.build_stop_board(rows, self.now)
        self.assertEqual([b["line"] for b in board], ["3", "2"])
        self.assertEqual(board[0]["in_min"], 5)
        self.assertEqual(board[1]["to"], "B-x")

    def test_same_route_same_minute_is_one_row(self):
        row = {
            "gtfs_ride__gtfs_route_id": 9,
            "departure_time": "2026-12-20T18:10:00+00:00",
            "gtfs_route__route_short_name": "9",
        }
        self.assertEqual(len(server.build_stop_board([row, dict(row)], self.now)), 1)


class RateLimit(unittest.TestCase):
    def test_burst_then_refill(self):
        server._buckets.clear()
        t0 = 1_000_000.0
        allowed = [
            server.allow_request("1.2.3.4", t0) for _ in range(server.RATE_LIMIT_PER_MIN + 5)
        ]
        self.assertEqual(sum(allowed), server.RATE_LIMIT_PER_MIN)
        self.assertTrue(server.allow_request("1.2.3.4", t0 + 60))

    def test_clients_are_independent(self):
        server._buckets.clear()
        for _ in range(server.RATE_LIMIT_PER_MIN):
            server.allow_request("a", 5.0)
        self.assertTrue(server.allow_request("b", 5.0))


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class RealDataFixture(unittest.TestCase):
    """Rows captured from the live feed (tests/fixtures/siri_sample.json). Rules run on real shapes."""

    @classmethod
    def setUpClass(cls):
        import json

        data = json.loads((FIXTURES / "siri_sample.json").read_text(encoding="utf-8"))
        cls.captured = datetime.fromisoformat(data["captured_at"])
        cls.rows = data["siri_rows"]

    def test_positions_are_inside_israel_and_unique(self):
        buses = server.build_buses(self.rows, {})
        self.assertTrue(buses)
        self.assertEqual(len({b["id"] for b in buses}), len(buses))
        for b in buses:
            self.assertTrue(29.0 <= b["lat"] <= 34.0 and 34.0 <= b["lon"] <= 36.0)

    def test_delay_rules_run_on_real_rows(self):
        found = server.left_late_delays(
            self.rows, self.captured, self.captured - timedelta(minutes=30)
        )
        for entry in found.values():
            self.assertGreater(entry["late_min"], server.DELAY_WARNING_MIN)
            self.assertIn(entry["kind"], {"left", "still", "first_seen"})

    def test_unusual_rules_run_on_real_rows(self):
        bunched = server.bunched_buses(self.rows)
        stops = server.long_stops(self.rows)
        for entry in bunched + stops:
            self.assertIn(entry["kind"], {"bunched", "long_stop"})
            self.assertIsInstance(entry["bus_id"], str)
            self.assertTrue(29.0 <= entry["lat"] <= 34.0 and 34.0 <= entry["lon"] <= 36.0)
        self.assertEqual(server.off_route_buses(self.rows, self.captured, lambda row: None), [])


class Bunching(unittest.TestCase):
    def test_two_buses_close_in_space_and_time(self):
        rows = [
            siri(id=1, siri_ride__vehicle_ref="1", lat=32.000),
            siri(
                id=2,
                siri_ride__vehicle_ref="2",
                lat=32.002,
                recorded_at_time="2026-12-20T18:00:30+00:00",
            ),
        ]
        found = server.bunched_buses(rows)
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["kind"], found[0]["severity"]), ("bunched", "info"))
        self.assertIn("vehicle-1", found[0]["bus_id"])
        self.assertIn("vehicle-2", found[0]["bus_id"])

    def test_far_apart_is_not_bunched(self):
        rows = [
            siri(siri_ride__vehicle_ref="1", lat=32.00),
            siri(siri_ride__vehicle_ref="2", lat=32.05),
        ]
        self.assertEqual(server.bunched_buses(rows), [])

    def test_other_lines_and_rows_without_vehicle_are_ignored(self):
        rows = [
            siri(siri_ride__vehicle_ref="1", lat=32.000),
            siri(siri_ride__vehicle_ref="2", lat=32.001, siri_route__line_ref=1111),
            siri(siri_ride__vehicle_ref=None, lat=32.001),
        ]
        self.assertEqual(server.bunched_buses(rows), [])


class LongStops(unittest.TestCase):
    def stand(self, minutes_list, lat=32.07, dist=5000, vehicle="7"):
        return [ping(1, m, dist, lat=lat, vehicle=vehicle) for m in minutes_list]

    def test_standing_mid_route_for_12_minutes_is_flagged_and_still_there(self):
        found = server.long_stops(self.stand(range(0, 16, 2)))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["kind"], "long_stop")
        self.assertIn("still there", found[0]["description"])

    def test_short_stop_is_not_flagged(self):
        self.assertEqual(server.long_stops(self.stand(range(0, 9, 2))), [])

    def test_moving_bus_is_not_flagged(self):
        rows = [ping(1, m, 5000, lat=32.07 + 0.001 * m) for m in range(0, 16, 2)]
        self.assertEqual(server.long_stops(rows), [])

    def test_at_first_stop_is_a_layover(self):
        self.assertEqual(server.long_stops(self.stand(range(0, 16, 2), dist=100)), [])

    def test_at_last_stop_is_skipped_when_length_is_known(self):
        rows = self.stand(range(0, 16, 2), dist=4900)
        self.assertEqual(server.long_stops(rows, lambda row: 5000), [])
        self.assertEqual(
            len(server.long_stops(rows)), 1
        )  # length unknown: not judged as the last stop


class OffRoute(unittest.TestCase):
    path = [[34.70, 32.00], [34.80, 32.00]]  # [lon, lat], runs east along lat 32.00
    now = datetime(2026, 12, 20, 18, 10, tzinfo=UTC)

    def run_rule(self, rows, path=path):
        return server.off_route_buses(rows, self.now, lambda row: path)

    def test_leaves_route_and_stays_off_is_flagged(self):
        rows = [ping(1, 0, 0, lat=32.000), ping(1, 4, 0, lat=32.002), ping(1, 6, 0, lat=32.002)]
        found = self.run_rule(rows)
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["kind"], found[0]["severity"]), ("off_route", "warning"))
        self.assertIn("off it for 2 min", found[0]["description"])

    def test_far_off_is_critical(self):
        rows = [ping(1, 0, 0, lat=32.000), ping(1, 4, 0, lat=32.005), ping(1, 6, 0, lat=32.005)]
        self.assertEqual(self.run_rule(rows)[0]["severity"], "critical")

    def test_single_noisy_fix_is_not_flagged(self):
        rows = [ping(1, 0, 0, lat=32.000), ping(1, 4, 0, lat=32.002), ping(1, 6, 0, lat=32.000)]
        self.assertEqual(self.run_rule(rows), [])

    def test_never_on_route_is_a_variant_mismatch_not_a_deviation(self):
        rows = [ping(1, 4, 0, lat=32.002), ping(1, 6, 0, lat=32.002)]
        self.assertEqual(self.run_rule(rows), [])

    def test_unknown_route_is_not_judged(self):
        rows = [ping(1, 0, 0, lat=32.000), ping(1, 4, 0, lat=32.002), ping(1, 6, 0, lat=32.002)]
        self.assertEqual(self.run_rule(rows, path=None), [])


class PathGeometry(unittest.TestCase):
    path = [[34.70, 32.00], [34.80, 32.00]]

    def test_point_on_path_is_zero_metres(self):
        self.assertLess(server.distance_to_path_m(self.path, 32.00, 34.75), 0.5)

    def test_point_beside_middle_is_its_offset(self):
        self.assertAlmostEqual(server.distance_to_path_m(self.path, 32.001, 34.75), 110.6, delta=1)

    def test_point_past_the_end_measures_to_the_end(self):
        self.assertTrue(900 < server.distance_to_path_m(self.path, 32.00, 34.81) < 1000)

    def test_path_length(self):
        self.assertTrue(9000 < server.path_length_m(self.path) < 9900)


class CacheTtlPeek(unittest.TestCase):
    def test_peek_returns_fresh_value_without_loading(self):
        cache = server.TTLCache(60)
        cache.get("k", lambda: 5)
        self.assertEqual(cache.peek("k"), 5)
        self.assertIsNone(cache.peek("missing"))


class RouteShapesForLine(unittest.TestCase):
    index = {
        (9806, 5): {"gtfs_route_id": 10, "line": "161", "operator_name": "Dan"},
        (9807, 6): {"gtfs_route_id": 11, "line": "161", "operator_name": "Egged"},
        (9900, 7): {"gtfs_route_id": None, "line": "161", "operator_name": "No id"},
        (1111, 8): {"gtfs_route_id": 12, "line": "480", "operator_name": "Other"},
    }

    def test_picks_every_operator_variant_with_a_route_id(self):
        routes, truncated = server.routes_named(self.index, "161")
        self.assertEqual(sorted(r["operator_name"] for r in routes), ["Dan", "Egged"])
        self.assertFalse(truncated)

    def test_cap_marks_the_result_truncated(self):
        routes, truncated = server.routes_named(self.index, "161", limit=1)
        self.assertEqual(len(routes), 1)
        self.assertTrue(truncated)

    def test_unknown_line_is_empty(self):
        self.assertEqual(server.routes_named(self.index, "999"), ([], False))

    def test_blank_or_long_query_returns_no_shapes_without_upstream_calls(self):
        saved = server.reference_routes
        server.reference_routes = lambda: self.fail("should not be called")
        try:
            self.assertEqual(server.shapes_payload("   ")["shapes"], [])
            self.assertEqual(server.shapes_payload("1" * 13)["shapes"], [])
        finally:
            server.reference_routes = saved


class StrideRetry(unittest.TestCase):
    def test_connection_dropped_mid_body_is_retried_then_succeeds(self):
        import http.client
        import io

        class Broken:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, *args):
                raise http.client.IncompleteRead(b"[{", 10)

        calls = {"n": 0}

        def fake_urlopen(url, timeout=None, context=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return Broken()
            return io.BytesIO(b'[{"id": 1}]')

        saved = (server.urllib.request.urlopen, server.time.sleep)
        server.urllib.request.urlopen = fake_urlopen
        server.time.sleep = lambda s: None
        try:
            rows = server.stride_get("x", {})
        finally:
            server.urllib.request.urlopen, server.time.sleep = saved
        self.assertEqual(rows, [{"id": 1}])
        self.assertEqual(calls["n"], 2)


class FeedAlert(unittest.TestCase):
    t0 = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)

    def test_short_blip_is_silent(self):
        watch = server.FeedWatch(timedelta(minutes=10))
        self.assertIsNone(watch.note(False, self.t0))
        self.assertIsNone(watch.note(False, self.t0 + timedelta(minutes=5)))
        self.assertIsNone(watch.note(True, self.t0 + timedelta(minutes=6)))
        self.assertFalse(watch.stopped)

    def test_stopped_fires_once_and_recovery_fires_once(self):
        watch = server.FeedWatch(timedelta(minutes=10))
        watch.note(False, self.t0)
        self.assertIsNone(watch.note(False, self.t0 + timedelta(minutes=9)))
        self.assertEqual(watch.note(False, self.t0 + timedelta(minutes=10)), "stopped")
        self.assertIsNone(watch.note(False, self.t0 + timedelta(minutes=20)))
        self.assertTrue(watch.stopped)
        self.assertEqual(watch.note(True, self.t0 + timedelta(minutes=21)), "recovered")
        self.assertIsNone(watch.note(True, self.t0 + timedelta(minutes=22)))
        self.assertFalse(watch.stopped)

    def test_unhealthy_since_is_the_first_bad_check(self):
        watch = server.FeedWatch(timedelta(minutes=10))
        watch.note(False, self.t0)
        watch.note(False, self.t0 + timedelta(minutes=3))
        self.assertEqual(watch.bad_since, self.t0)

    def test_post_without_webhook_does_nothing(self):
        saved = server.ALERT_WEBHOOK_URL
        server.ALERT_WEBHOOK_URL = ""
        try:
            self.assertIsNone(server.post_alert("stopped", self.t0))
        finally:
            server.ALERT_WEBHOOK_URL = saved


class UnusualDoesNotDeadlock(unittest.TestCase):
    def test_unusual_list_loads_the_window_without_waiting_on_its_own_lock(self):
        import threading

        saved = (server._fetch_slice, server.reference_routes)
        server._delays_cache._items.clear()
        server._fetch_slice = lambda start, end: []
        server.reference_routes = lambda: {}
        result = {}
        worker = threading.Thread(
            target=lambda: result.update(value=server.cached_unusual()), daemon=True
        )
        try:
            worker.start()
            worker.join(10)
            self.assertFalse(
                worker.is_alive(), "cached_unusual hung: it re-entered its own cache lock"
            )
            self.assertEqual(result.get("value"), [])
        finally:
            server._fetch_slice, server.reference_routes = saved
            server._delays_cache._items.clear()


class Walking(unittest.TestCase):
    def test_estimate_is_labelled_and_scales_with_distance(self):
        near, far = server.walk_estimate(100), server.walk_estimate(1000)
        self.assertTrue(near["estimate"] and far["estimate"])
        self.assertEqual(near["metres"], 130)
        self.assertGreater(far["minutes"], near["minutes"])
        self.assertEqual(server.walk_estimate(0)["minutes"], 0)

    def test_nearby_is_sorted_limited_and_within_radius(self):
        stops = [
            {
                "id": 1,
                "name": "far",
                "city": "",
                "code": "",
                "lat": 32.02,
                "lon": 34.8,
            },  # about 2.2 km
            {
                "id": 2,
                "name": "near",
                "city": "",
                "code": "",
                "lat": 32.0005,
                "lon": 34.8,
            },  # about 55 m
            {
                "id": 3,
                "name": "mid",
                "city": "",
                "code": "",
                "lat": 32.002,
                "lon": 34.8,
            },  # about 220 m
        ]
        self.assertEqual(
            [s["id"] for s in server.nearby_stops(stops, 32.0, 34.8, radius_m=400)], [2, 3]
        )
        self.assertEqual(
            [s["id"] for s in server.nearby_stops(stops, 32.0, 34.8, radius_m=5000, limit=2)],
            [2, 3],
        )
        self.assertEqual(
            [s["id"] for s in server.nearby_stops(stops, 32.0, 34.8, radius_m=5000)], [2, 3, 1]
        )


def visit(ride, stop, seq, when, route=10, name=None):
    return {
        "gtfs_ride_id": ride,
        "gtfs_stop_id": stop,
        "stop_sequence": seq,
        "arrival_time": when,
        "departure_time": when,
        "gtfs_ride__gtfs_route_id": route,
        "gtfs_route__route_short_name": str(route),
        "gtfs_route__agency_name": "x",
        "gtfs_route__line_ref": route,
        "gtfs_route__operator_ref": 3,
        "gtfs_stop__name": name or f"stop {stop}",
        "gtfs_stop__city": "",
    }


class Connections(unittest.TestCase):
    now = datetime(2026, 12, 20, 18, 0, tzinfo=UTC)
    A, B, X = 1, 9, 5

    def rides(self, second_dep="2026-12-20T18:25:00+00:00"):
        a_rides = {
            1: [
                visit(1, self.A, 1, "2026-12-20T18:10:00+00:00", route=10),
                visit(1, self.X, 5, "2026-12-20T18:20:00+00:00", route=10),
            ]
        }
        b_rides = {
            2: [
                visit(2, self.X, 2, second_dep, route=20),
                visit(2, self.B, 6, "2026-12-20T18:40:00+00:00", route=20),
            ]
        }
        return a_rides, b_rides

    def test_one_change_is_found_with_both_legs(self):
        a, b = self.rides()
        found = server.plan_connections(a, b, self.A, self.B, self.now)
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual((c["minutes"], c["changes"], c["change_stop"]["id"]), (30, 1, self.X))
        self.assertEqual([leg["line"] for leg in c["legs"]], ["10", "20"])

    def test_too_short_a_change_is_refused(self):
        a, b = self.rides(second_dep="2026-12-20T18:21:00+00:00")  # 1 min to change
        self.assertEqual(server.plan_connections(a, b, self.A, self.B, self.now), [])

    def test_too_long_a_wait_is_refused(self):
        a, b = self.rides(second_dep="2026-12-20T19:30:00+00:00")  # 70 min wait
        self.assertEqual(server.plan_connections(a, b, self.A, self.B, self.now), [])

    def test_ride_that_goes_direct_is_not_a_connection(self):
        a, b = self.rides()
        a[1].append(visit(1, self.B, 9, "2026-12-20T18:35:00+00:00", route=10))
        self.assertEqual(server.plan_connections(a, b, self.A, self.B, self.now), [])


class RouteChanges(unittest.TestCase):
    def row(self, short, long_name, op=5):
        return {
            "route_short_name": short,
            "route_long_name": long_name,
            "operator_ref": op,
            "line_ref": 1,
            "agency_name": "דן",
        }

    def test_added_and_removed_variants_are_reported_per_line(self):
        before = [self.row("55", "A<->B-1#"), self.row("55", "A<->C-1#"), self.row("7", "X<->Y-1#")]
        today = [self.row("55", "A<->B-1#"), self.row("55", "A<->D-1#"), self.row("7", "X<->Y-1#")]
        changes = server.route_changes(today, before)
        self.assertEqual(len(changes), 1)
        c = changes[0]
        self.assertEqual(c["line"], "55")
        self.assertEqual(c["added"], [{"from": "A", "to": "D"}])
        self.assertEqual(c["removed"], [{"from": "A", "to": "C"}])

    def test_whole_list_moves_are_noise_not_changes(self):
        before = [self.row("8", f"P{i}<->Q{i}-1#") for i in range(6)]
        today = [self.row("8", f"R{i}<->S{i}-1#") for i in range(6)]
        self.assertEqual(server.route_changes(today, before), [])

    def test_unnamed_lines_are_skipped(self):
        self.assertEqual(
            server.route_changes([self.row("nan", "A<->B-1#")], [self.row("nan", "C<->D-1#")]), []
        )

    def test_unchanged_lines_and_lines_missing_a_day_are_not_reported(self):
        same = [self.row("3", "P<->Q-1#")]
        self.assertEqual(server.route_changes(same, same), [])
        self.assertEqual(server.route_changes([self.row("9", "M<->N-1#")], []), [])



class AreaPayload(unittest.TestCase):
    """The iOS live map's squares: /api/area must exist in the repo server,
    or a redeploy from main breaks the app (it was live-only before)."""

    def payload(self):
        return {
            "fetched_at": "2026-12-27T10:00:00+00:00",
            "names_available": True,
            "stale": False,
            "count": 3,
            "late": 1,
            "buses": [
                {"id": "a", "lat": 32.075, "lon": 34.79, "delay_min": 7},
                {"id": "b", "lat": 32.099, "lon": 34.799, "delay_min": 0},
                {"id": "c", "lat": 32.10, "lon": 34.79, "delay_min": 9},  # next square north
                {"id": "d", "lat": 31.78, "lon": 35.21, "delay_min": 0},
            ],
        }

    def test_square_keeps_only_its_buses_and_recounts(self):
        area = server.area_payload(self.payload(), 320, 347)
        self.assertEqual([b["id"] for b in area["buses"]], ["a", "b"])
        self.assertEqual(area["count"], 2)
        self.assertEqual(area["late"], 1)
        self.assertEqual(area["fetched_at"], "2026-12-27T10:00:00+00:00")
        self.assertFalse(area["stale"])

    def test_empty_square_is_empty_not_an_error(self):
        area = server.area_payload(self.payload(), 300, 350)
        self.assertEqual(area["buses"], [])
        self.assertEqual(area["count"], 0)


class PageWiring(unittest.TestCase):
    def page(self):
        from pathlib import Path

        return (Path(__file__).resolve().parent.parent / "public" / "index.html").read_text()

    def test_labels_traffic_and_freshness_are_wired(self):
        html = self.page()
        assert 'id: "bus-labels"' in html and "minzoom: 12" in html
        assert 'id="traffic"' in html and "trafficFeatures" in html
        assert "status_newest" in html and "loading_buses" in html
        # The planner does one-change rides; the page must not claim direct only.
        assert "Direct rides only" not in html



class BusLatency(unittest.TestCase):
    """Positions must not queue behind delays, the timetable, or a slow upstream."""

    def setUp(self):
        self.saved = {}
        for name in ("stride_get", "fetch_position_rows", "peek_routes", "peek_delays",
                     "_refresh_positions_background", "_refresh_delays_background"):
            self.saved[name] = getattr(server, name)
        server._positions_cache.clear()
        server._delays_cache.clear()
        server._last_good.clear()

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(server, name, value)
        server._positions_cache.clear()
        server._delays_cache.clear()
        server._last_good.clear()
        with server._delays_lock:
            server._last_delays = {}
            server._last_delays_at = None

    def test_positions_ttl_is_ten_seconds(self):
        self.assertEqual(server.POSITIONS_TTL, 10)

    def test_sparse_but_fresh_window_is_not_widened(self):
        now = datetime(2026, 12, 27, 19, 11, tzinfo=UTC)
        calls = []

        def fake_get(endpoint, params, attempts=2, timeout=30):
            calls.append((attempts, timeout))
            return [siri(recorded_at_time="2026-12-27T19:10:30+00:00")] * 3

        server.stride_get = fake_get
        rows, window_min, _truncated = server.fetch_position_rows(now)
        self.assertEqual(len(rows), 3)
        self.assertEqual(window_min, 6)  # the ingestion-lag window, not widened
        self.assertEqual(len(calls), 1)  # no wide fetch full of old ghosts
        self.assertEqual(calls[0][0], 1)  # no retry
        self.assertLessEqual(calls[0][1], server.POSITIONS_DEADLINE_S)

    def test_empty_window_widens_step_by_step_under_the_same_deadline(self):
        # Sparse *and* stale (newest report past the feed-behind mark):
        # widen 6 -> 15 -> 30 so a quiet feed shows last-known positions,
        # labelled with the window used, all under the one deadline.
        now = datetime(2026, 12, 27, 19, 11, tzinfo=UTC)
        old = siri(recorded_at_time="2026-12-27T19:05:00+00:00")
        answers = [[], [old], [old, old]]
        calls = []
        server.stride_get = lambda *a, **k: (calls.append(k), answers.pop(0))[1]
        rows, window_min, _truncated = server.fetch_position_rows(now)
        self.assertEqual(len(rows), 2)
        self.assertEqual(window_min, 30)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c["attempts"] == 1 for c in calls))

    def test_peek_delays_returns_last_known_and_refreshes_behind(self):
        started = []
        server._refresh_delays_background = lambda: started.append(True)
        with server._delays_lock:
            server._last_delays = {"vehicle-100": {"late_min": 9, "description": "late"}}
            server._last_delays_at = server.time.monotonic() - 300
        delays, age = server.peek_delays()
        self.assertEqual(delays["vehicle-100"]["late_min"], 9)
        self.assertGreaterEqual(age, 300)
        self.assertEqual(started, [True])

    def test_positions_loader_peeks_names_and_delays_and_reports_ping_ages(self):
        now = datetime.now(UTC)
        rows = [
            siri(id=1, siri_ride__vehicle_ref="100",
                 recorded_at_time=(now - timedelta(seconds=60)).isoformat()),
            siri(id=2, siri_ride__vehicle_ref="200", lat=32.08,
                 recorded_at_time=(now - timedelta(seconds=180)).isoformat()),
        ]
        server.fetch_position_rows = lambda _now: (rows, 6, False)
        server.peek_routes = lambda: ({}, False)
        # Fresh late list with no hit for either bus: authoritative, delay cleared.
        server.peek_delays = lambda: ({"vehicle-100": {"late_min": 12, "description": "left late"}}, 5)
        payload = server.cached_positions()
        self.assertFalse(payload["names_available"])
        self.assertEqual(payload["delays_age_s"], 5)
        by_id = {b["id"]: b for b in payload["buses"]}
        self.assertEqual(by_id["vehicle-100"]["delay_min"], 12)
        self.assertEqual(by_id["vehicle-200"]["delay_min"], 0)
        self.assertEqual(payload["window_min"], 6)
        self.assertEqual(payload["quiet_dropped"], 0)
        self.assertIsNotNone(payload["newest_ping_at"])
        self.assertEqual(payload["newest_ping"], payload["newest_ping_at"])
        self.assertGreaterEqual(payload["median_ping_age_s"], 110)
        self.assertLessEqual(payload["median_ping_age_s"], 130)

    def test_annotate_ages_the_median_and_marks_stale_past_the_ttl(self):
        payload = {"fetched_at": "2026-12-27T19:11:00+00:00", "buses": [],
                   "newest_ping_at": "2026-12-27T19:10:00+00:00", "median_ping_age_s": 145}
        fresh = server.annotate_positions(payload, 3)
        self.assertFalse(fresh["stale"])
        self.assertEqual((fresh["cache_age_s"], fresh["median_ping_age_s"]), (3, 148))
        stale = server.annotate_positions(payload, 87)
        self.assertTrue(stale["stale"])
        self.assertEqual(stale["median_ping_age_s"], 232)

    def test_stale_answer_is_served_at_once_while_a_refresh_runs(self):
        payload = {"fetched_at": "2026-12-27T19:11:00+00:00", "buses": [],
                   "newest_ping_at": None, "median_ping_age_s": 145}
        server._positions_cache._items["all"] = (server.time.time() - 30, payload)
        started = []
        server._refresh_positions_background = lambda: started.append(True)
        served = server.positions_or_last_good()
        self.assertTrue(served["stale"])
        self.assertGreaterEqual(served["cache_age_s"], 30)
        self.assertEqual(started, [True])

    def test_fresh_answer_does_not_start_a_refresh(self):
        payload = {"fetched_at": "2026-12-27T19:11:00+00:00", "buses": [],
                   "newest_ping_at": None, "median_ping_age_s": 60}
        server._positions_cache._items["all"] = (server.time.time() - 2, payload)
        server._refresh_positions_background = lambda: self.fail("no refresh when fresh")
        served = server.positions_or_last_good()
        self.assertFalse(served["stale"])

    def test_area_carries_honest_fields_for_its_square(self):
        payload = {
            "fetched_at": "2026-12-27T19:11:00+00:00", "names_available": True,
            "stale": True, "cache_age_s": 30, "delays_age_s": 42,
            "buses": [
                {"id": "a", "lat": 32.075, "lon": 34.79, "delay_min": 0,
                 "at": "2026-12-27T19:10:00+00:00"},
                {"id": "b", "lat": 32.08, "lon": 34.79, "delay_min": 0,
                 "at": "2026-12-27T19:08:00+00:00"},
            ],
        }
        area = server.area_payload(payload, 320, 347)
        self.assertTrue(area["stale"])
        self.assertEqual(area["cache_age_s"], 30)
        self.assertEqual(area["newest_ping_at"], "2026-12-27T19:10:00+00:00")
        self.assertEqual(area["median_ping_age_s"], 150)  # 120 at fetch + 30 served later

    def test_memory_cache_peek_never_waits_for_a_loader(self):
        import threading

        cache = server.MemoryCache(ttl=10, stale_grace=60)
        release = threading.Event()
        worker = threading.Thread(
            target=lambda: cache.get("k", lambda: (release.wait(5), "v")[1]), daemon=True
        )
        worker.start()
        try:
            self.assertIsNone(cache.peek("k"))  # answers at once, mid-load
            self.assertIsNone(cache.peek_stale("k"))
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(cache.peek("k"), "v")
        cache._items["k"] = (server.time.time() - 30, "v")  # expired, within grace
        self.assertIsNone(cache.peek("k"))
        value, age = cache.peek_stale("k")
        self.assertEqual(value, "v")
        self.assertGreaterEqual(age, 30)

    def test_memory_cache_loads_once_for_concurrent_callers(self):
        import threading

        cache = server.MemoryCache(ttl=10)
        calls = {"n": 0}

        def loader():
            calls["n"] += 1
            server.time.sleep(0.05)
            return "v"

        threads = [threading.Thread(target=lambda: cache.get("k", loader)) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        self.assertEqual(calls["n"], 1)


if __name__ == "__main__":
    unittest.main()


class UnknownLine(unittest.TestCase):
    def test_clean_line_drops_nan_like_values(self):
        for value in (None, float("nan"), "nan", "NaN", " none ", "", "null"):
            self.assertEqual(server.clean_line(value), "", repr(value))
        self.assertEqual(server.clean_line(" 480 "), "480")
        self.assertEqual(server.clean_line(161), "161")

    def test_nan_route_short_name_never_reaches_a_bus(self):
        index = server.build_route_index([route(9806, 5, short=float("nan"))])
        self.assertEqual(index[(9806, 5)]["line"], "9806")
        bus = server.build_buses([siri()], index)[0]
        self.assertNotIn(bus["line"].lower(), {"nan", "none", ""})

    def test_client_shows_question_mark_for_unknown_line(self):
        html = (Path(server.__file__).parent / "public" / "index.html").read_text()
        self.assertIn("line: lineLabel(b.line)", html)
        self.assertIn('id="status-retry"', html)
        self.assertIn('id="map-error"', html)
