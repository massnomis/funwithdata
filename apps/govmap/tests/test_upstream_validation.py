"""Upstream-answer validation contract. Stdlib unittest, no live network:
the upstream opener is always a fake.

Pins three behaviours:
- a malformed HTTP-200 upstream answer is an honest 502 and is never
  cached, so the visitor's retry reaches upstream again instead of
  replaying the same bad body for the whole cache TTL;
- place-search rows that are not usable places (non-object rows,
  non-finite or out-of-area coordinates, no name) are skipped, and a
  non-list answer is an upstream error, not "no places found";
- WFS answers served to the browser are strict JSON (no NaN/Infinity),
  internal identifiers are dropped whatever their casing, and
  impossible area values are dropped rather than shown as fact.
"""

import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402

GOOD_WFS = b'{"type":"FeatureCollection","features":[]}'
PNG = b"\x89PNG\r\n\x1a\n" + b"tile-bytes"
TILE = {"layers": ["parcel_all"], "bbox": ["3870000,3780000,3880000,3790000"]}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def sequence_upstream(bodies):
    """Upstream whose opener answers bodies in order (last one repeats)."""
    calls = []

    def opener(req, timeout=None):
        calls.append(req.full_url)
        return FakeResponse(bodies[min(len(calls) - 1, len(bodies) - 1)])

    return server.Upstream(opener=opener), calls


def strict_loads(body):
    def reject(constant):
        raise ValueError(f"non-strict JSON constant {constant}")

    return json.loads(body, parse_constant=reject)


class MalformedAnswerNotCachedTest(unittest.TestCase):
    def test_wfs_malformed_answer_is_not_cached(self):
        upstream, calls = sequence_upstream([b"<html>maintenance</html>", GOOD_WFS])
        with self.assertRaises(server.UpstreamError):
            server.wfs_query({"gush": ["6904"]}, upstream)
        body, cached = server.wfs_query({"gush": ["6904"]}, upstream)
        self.assertEqual(strict_loads(body)["features"], [])
        self.assertFalse(cached)  # retry really went upstream again
        self.assertEqual(len(calls), 2)
        _body, cached = server.wfs_query({"gush": ["6904"]}, upstream)
        self.assertTrue(cached)  # the good answer caches as before
        self.assertEqual(len(calls), 2)

    def test_wms_xml_exception_is_not_cached_as_a_tile(self):
        upstream, calls = sequence_upstream(
            [b"<?xml version='1.0'?><ServiceException/>", PNG]
        )
        with self.assertRaises(server.UpstreamError):
            server.wms_tile(TILE, upstream)
        body, cached = server.wms_tile(TILE, upstream)
        self.assertEqual(body, PNG)
        self.assertFalse(cached)
        self.assertEqual(len(calls), 2)

    def test_search_malformed_answer_is_not_cached(self):
        upstream, calls = sequence_upstream([b"not json", b"[]"])
        with self.assertRaises(server.UpstreamError):
            server.place_search("Haifa", upstream)
        body, cached = server.place_search("Haifa", upstream)
        self.assertEqual(strict_loads(body), {"results": []})
        self.assertFalse(cached)
        self.assertEqual(len(calls), 2)


class PlaceSearchRowsTest(unittest.TestCase):
    def search(self, rows):
        upstream, _calls = sequence_upstream([json.dumps(rows).encode()])
        body, _cached = server.place_search("Haifa", upstream)
        return strict_loads(body)["results"]

    def test_unusable_rows_are_skipped_not_fatal(self):
        rows = [
            42,
            "a string row",
            None,
            {"display_name": "nan lat", "lat": "nan", "lon": "34.99"},
            {"display_name": "inf lon", "lat": "32.79", "lon": "inf"},
            {"display_name": "off the map", "lat": "999", "lon": "34.99"},
            {"display_name": "wrong hemisphere", "lat": "-32.79", "lon": "34.99"},
            {"display_name": "", "lat": "32.79", "lon": "34.99"},
            {"lat": "32.79", "lon": "34.99"},
            {"display_name": "חיפה, ישראל", "lat": "32.79", "lon": "34.99"},
        ]
        self.assertEqual(
            self.search(rows), [{"name": "חיפה, ישראל", "lat": 32.79, "lon": 34.99}]
        )

    def test_non_list_answer_is_an_upstream_error_not_no_results(self):
        for body in (b'{"error":"Unable to geocode"}', b'"oops"', b"42"):
            upstream, _calls = sequence_upstream([body])
            with self.assertRaises(server.UpstreamError, msg=body):
                server.place_search("Haifa", upstream)

    def test_empty_list_is_genuinely_no_results(self):
        self.assertEqual(self.search([]), [])


class CleanGeojsonTest(unittest.TestCase):
    def test_non_finite_constants_are_rejected(self):
        for body in (
            b'{"type":"FeatureCollection","features":[{"type":"Feature",'
            b'"geometry":null,"properties":{"legal_area":NaN}}]}',
            b'{"type":"FeatureCollection","features":[{"type":"Feature",'
            b'"geometry":{"type":"Point","coordinates":[Infinity,32.07]},'
            b'"properties":{}}]}',
        ):
            with self.assertRaises(server.UpstreamError, msg=body):
                server.clean_geojson(body)

    def test_internal_ids_dropped_whatever_the_casing(self):
        doc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": None,
                    "properties": {
                        "gush_num": 6904,
                        "OWNER": 67809,
                        "GlobalID": "{x}",
                        "ObjectId": 1,
                        "BLOCKID": 2,
                    },
                }
            ],
        }
        props = strict_loads(server.clean_geojson(json.dumps(doc).encode()))[
            "features"
        ][0]["properties"]
        self.assertEqual(props, {"gush_num": 6904})

    def test_impossible_areas_dropped_plausible_areas_kept(self):
        def cleaned(legal, shape):
            doc = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": None,
                        "properties": {"legal_area": legal, "shape_area": shape},
                    }
                ],
            }
            body = server.clean_geojson(json.dumps(doc).encode())
            return strict_loads(body)["features"][0]["properties"]

        self.assertEqual(
            cleaned(263, 253.5), {"legal_area": 263, "shape_area": 253.5}
        )
        for bad in (-5, 0, "263", True, None):
            self.assertEqual(cleaned(bad, bad), {}, msg=repr(bad))

    def test_overflowing_area_literal_does_not_break_the_answer(self):
        # 1e999 parses to float('inf') without hitting parse_constant.
        body = (
            b'{"type":"FeatureCollection","features":[{"type":"Feature",'
            b'"geometry":null,"properties":{"legal_area":1e999,"gush_num":1}}]}'
        )
        props = strict_loads(server.clean_geojson(body))["features"][0][
            "properties"
        ]
        self.assertEqual(props, {"gush_num": 1})


class ParseWfsQueryEdgesTest(unittest.TestCase):
    def test_unknown_parameter_rejected_like_wms(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"gush": ["6904"], "format": ["xml"]})

    def test_parcel_without_gush_is_not_silently_ignored(self):
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query(
                {"bbox": ["34.77,32.06,34.78,32.07"], "parcel": ["106"]}
            )
        with self.assertRaises(server.BadRequest):
            server.parse_wfs_query({"parcel": ["106"]})


if __name__ == "__main__":
    unittest.main()
