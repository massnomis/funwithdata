"""Nearby-stop expansion for the trip planner. Fake rows only, no network.

Shape mirrors the live pair that returned "No rides": the picked origin
has no useful ride, a stop 47 m away has a one-change ride, and an
absurd direct detour exists beside it.
"""

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402

NOW = datetime(2026, 12, 28, 18, 16, tzinfo=UTC)
# Picked stops and their neighbours (ids as in the live case).
FROM, FROM_NEAR = 51440018, 51440539  # 47 m north
TO, TO_NEAR = 51440308, 51440003
CHANGE = 777


def visit(ride, stop, seq, when, route=61, name=None):
    return {
        "gtfs_ride_id": ride,
        "gtfs_stop_id": stop,
        "stop_sequence": seq,
        "arrival_time": when,
        "departure_time": when,
        "gtfs_ride__gtfs_route_id": route,
        "gtfs_route__route_short_name": str(route),
        "gtfs_route__agency_name": "דן",
        "gtfs_route__line_ref": route,
        "gtfs_route__operator_ref": 3,
        "gtfs_stop__name": name or f"stop {stop}",
        "gtfs_stop__city": "תל אביב יפו",
        "gtfs_stop__lat": 32.08,
        "gtfs_stop__lon": 34.78,
    }


def candidates(exact, near, metres=47):
    return [
        {"id": exact, "name": "picked", "distance_m": 0,
         "walk": server.walk_estimate(0)},
        {"id": near, "name": "neighbour", "distance_m": metres,
         "walk": server.walk_estimate(metres)},
    ]


class CandidateStops(unittest.TestCase):
    def stops(self):
        return [
            {"id": FROM, "name": "picked", "city": "", "code": "1",
             "lat": 32.082493, "lon": 34.781427},
            {"id": FROM_NEAR, "name": "near", "city": "", "code": "2",
             "lat": 32.082914, "lon": 34.781176},  # ~52 m
            {"id": 999, "name": "far", "city": "", "code": "3",
             "lat": 32.10, "lon": 34.78},  # ~2 km, outside 500 m
        ]

    def test_exact_leads_then_neighbours_within_radius(self):
        found = server.candidate_stops(self.stops(), FROM)
        self.assertEqual([c["id"] for c in found], [FROM, FROM_NEAR])
        self.assertEqual(found[0]["walk"]["minutes"], 0)
        self.assertEqual(found[1]["walk"]["minutes"], 1)

    def test_unknown_exact_stop_falls_back_to_exact_only(self):
        found = server.candidate_stops(self.stops(), 424242)
        self.assertEqual([c["id"] for c in found], [424242])
        self.assertEqual(found[0]["walk"]["minutes"], 0)

    def test_cap_is_respected(self):
        stops = [{"id": FROM, "name": "p", "city": "", "code": "",
                  "lat": 32.08, "lon": 34.78}]
        stops += [{"id": 100 + i, "name": "n", "city": "", "code": "",
                   "lat": 32.08 + i * 0.0001, "lon": 34.78}
                  for i in range(1, 30)]
        self.assertEqual(len(server.candidate_stops(stops, FROM)), 10)


class NearbyConnections(unittest.TestCase):
    def rides(self):
        # Exact origin: a ride that never reaches the destination area.
        # Neighbour origin: line 61 to the change stop, then to TO.
        a_rides = {
            1: [visit(1, FROM, 1, "2026-12-28T18:20:00+00:00", route=5),
                visit(1, 555, 5, "2026-12-28T18:35:00+00:00", route=5)],
            2: [visit(2, FROM_NEAR, 1, "2026-12-28T18:22:00+00:00",
                      name="עיריית תל אביב - יפו/אבן גבירול"),
                visit(2, CHANGE, 6, "2026-12-28T18:32:00+00:00",
                      name="טרומפלדור/בן יהודה")],
        }
        b_rides = {
            3: [visit(3, CHANGE, 2, "2026-12-28T18:36:00+00:00", route=66),
                visit(3, TO, 7, "2026-12-28T18:44:00+00:00", route=66,
                      name="בן יהודה/ז'בוטינסקי")],
        }
        return a_rides, b_rides

    def test_exact_empty_but_neighbour_yields_connection_with_walk(self):
        a, b = self.rides()
        exact_only = server.plan_connections(a, b, FROM, TO, NOW)
        self.assertEqual(exact_only, [])
        found = server.plan_connections(
            a, b, {FROM, FROM_NEAR}, {TO, TO_NEAR}, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR),
            dest_candidates=candidates(TO, TO_NEAR),
            from_id=FROM, to_id=TO)
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual(c["legs"][0]["line"], "61")
        self.assertEqual(c["board"]["id"], FROM_NEAR)
        self.assertEqual(c["alight"]["id"], TO)
        self.assertEqual(c["walk_from"]["minutes"], 1)
        self.assertEqual(c["walk_from"]["from_stop_id"], FROM)
        self.assertEqual(c["walk_from"]["to_stop_id"], FROM_NEAR)
        self.assertTrue(c["walk_from"]["estimate"])
        self.assertEqual(c["walk_to"]["minutes"], 0)
        self.assertEqual(c["total_minutes"], c["minutes"] + 1)
        self.assertTrue(c["expanded"])

    def test_change_stop_inside_destination_set_is_not_a_change(self):
        a, b = self.rides()
        a[2][1] = visit(2, TO_NEAR, 6, "2026-12-28T18:32:00+00:00")
        b[3][0] = visit(3, TO_NEAR, 2, "2026-12-28T18:36:00+00:00", route=66)
        found = server.plan_connections(
            a, b, {FROM, FROM_NEAR}, {TO, TO_NEAR}, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR),
            dest_candidates=candidates(TO, TO_NEAR),
            from_id=FROM, to_id=TO)
        self.assertEqual(found, [])  # ride 2 is direct to a dest candidate


class NearbyDirect(unittest.TestCase):
    def test_dest_side_expansion_and_exact_hit_walk_zero(self):
        origin = [visit(1, FROM, 1, "2026-12-28T18:20:00+00:00", route=5),
                  visit(2, FROM, 1, "2026-12-28T18:25:00+00:00", route=7)]
        dest = [visit(1, TO_NEAR, 9, "2026-12-28T18:40:00+00:00", route=5,
                      name="near dest"),
                visit(2, TO, 9, "2026-12-28T18:45:00+00:00", route=7)]
        trips = server.plan_direct_trips(
            origin, dest, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR),
            dest_candidates=candidates(TO, TO_NEAR, metres=200),
            from_id=FROM, to_id=TO)
        self.assertEqual(len(trips), 2)
        near, exact = trips[0], trips[1]
        self.assertEqual(near["alight"]["id"], TO_NEAR)
        self.assertGreater(near["walk_to"]["minutes"], 0)
        self.assertEqual(near["walk_to"]["from_stop_id"], TO_NEAR)
        self.assertEqual(near["walk_to"]["to_stop_id"], TO)
        self.assertEqual(near["total_minutes"],
                         near["minutes"] + near["walk_to"]["minutes"])
        self.assertEqual(exact["walk_from"]["minutes"], 0)
        self.assertEqual(exact["walk_to"]["minutes"], 0)
        self.assertFalse(exact["expanded"])

    def test_same_ride_at_two_origin_candidates_shows_once_nearest(self):
        origin = [visit(1, FROM_NEAR, 2, "2026-12-28T18:21:00+00:00"),
                  visit(1, FROM, 1, "2026-12-28T18:20:00+00:00")]
        dest = [visit(1, TO, 9, "2026-12-28T18:40:00+00:00")]
        trips = server.plan_direct_trips(
            origin, dest, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR),
            dest_candidates=candidates(TO, TO_NEAR),
            from_id=FROM, to_id=TO)
        self.assertEqual(len(trips), 1)
        self.assertEqual(trips[0]["board"]["id"], FROM)

    def test_unreachable_walk_is_not_offered(self):
        origin = [visit(1, FROM_NEAR, 1, "2026-12-28T18:16:30+00:00")]
        dest = [visit(1, TO, 9, "2026-12-28T18:40:00+00:00")]
        trips = server.plan_direct_trips(
            origin, dest, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR, metres=400),
            dest_candidates=candidates(TO, TO_NEAR),
            from_id=FROM, to_id=TO)
        self.assertEqual(trips, [])

    def test_sort_is_final_arrival_including_walk(self):
        # Ride A arrives at the bus stop first but its final walk makes
        # it later at the picked destination than ride B.
        origin = [visit(1, FROM, 1, "2026-12-28T18:20:00+00:00", route=5),
                  visit(2, FROM, 1, "2026-12-28T18:20:00+00:00", route=7)]
        dest = [visit(1, TO_NEAR, 9, "2026-12-28T18:40:00+00:00", route=5),
                visit(2, TO, 9, "2026-12-28T18:42:00+00:00", route=7)]
        trips = server.plan_direct_trips(
            origin, dest, NOW,
            origin_candidates=candidates(FROM, FROM_NEAR),
            dest_candidates=candidates(TO, TO_NEAR, metres=400),
            from_id=FROM, to_id=TO)
        self.assertEqual([t["line"] for t in trips], ["7", "5"])


class AbsurdDetours(unittest.TestCase):
    def item(self, total):
        return {"total_minutes": total, "minutes": total}

    def test_absurd_direct_dropped_when_sensible_connection_exists(self):
        trips = [self.item(95)]       # via the university
        conns = [self.item(29)]       # the sensible one-change ride
        kept_t, kept_c = server.filter_absurd_detours(trips, conns, 1900)
        self.assertEqual(kept_t, [])
        self.assertEqual(len(kept_c), 1)

    def test_overshoot_dropped_beside_sensible_option(self):
        # A 52-minute overshoot beside a 25-minute ride for a ~2 km trip.
        kept_t, kept_c = server.filter_absurd_detours(
            [self.item(52)], [self.item(25)], 1900)
        self.assertEqual(kept_t, [])
        self.assertEqual(len(kept_c), 1)

    def test_everything_slow_keeps_everything(self):
        trips, conns = [self.item(95)], [self.item(90)]
        kept_t, kept_c = server.filter_absurd_detours(trips, conns, 1900)
        self.assertEqual((len(kept_t), len(kept_c)), (1, 1))

    def test_unknown_distance_keeps_everything(self):
        kept_t, _ = server.filter_absurd_detours([self.item(95)], [], None)
        self.assertEqual(len(kept_t), 1)


class RideIdOrdering(unittest.TestCase):
    def test_soonest_rides_survive_the_cap(self):
        rows = [visit(9, FROM, 1, "2026-12-28T20:00:00+00:00"),
                visit(8, FROM, 1, "2026-12-28T18:20:00+00:00"),
                visit(8, FROM_NEAR, 2, "2026-12-28T18:22:00+00:00")]
        self.assertEqual(server._ride_ids_by_time(rows, 1), [8])


class CandidateVisitsFetch(unittest.TestCase):
    def setUp(self):
        self.saved = (server.stride_list_all, server.stop_visits)
        server._stop_visits_cache.clear()

    def tearDown(self):
        server.stride_list_all, server.stop_visits = self.saved
        server._stop_visits_cache.clear()

    def test_one_comma_call_for_all_candidates(self):
        calls = []
        server.stride_list_all = lambda ep, params: (
            calls.append((ep, params)), [{"gtfs_stop_id": FROM}])[1]
        rows = server._candidate_visits(
            candidates(FROM, FROM_NEAR), server.TRIP_WINDOW, NOW, FROM)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0][1]["gtfs_stop_ids"], f"{FROM},{FROM_NEAR}")

    def test_comma_failure_falls_back_to_exact_stop(self):
        def boom(ep, params):
            raise server.UpstreamError("timeout")
        server.stride_list_all = boom
        server.stop_visits = lambda sid, window, now: [{"gtfs_stop_id": sid}]
        rows = server._candidate_visits(
            candidates(FROM, FROM_NEAR), server.TRIP_WINDOW, NOW, FROM)
        self.assertEqual(rows, [{"gtfs_stop_id": FROM}])


if __name__ == "__main__":
    unittest.main()
