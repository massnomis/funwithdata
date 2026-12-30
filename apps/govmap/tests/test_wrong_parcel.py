"""Wrong-parcel regression: upstream CQL may not narrow, so a search
for 6904/106 returned parcel 1 first and the card showed parcel 1.
Both server and client must post-filter to the requested parcel.
No live network: fake opener only."""

import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server  # noqa: E402

HTML = (Path(__file__).resolve().parents[1] / "index.html").read_text(encoding="utf-8")


def feat(gush, parcel):
    return {"type": "Feature", "geometry": None,
            "properties": {"gush_num": gush, "parcel": parcel, "legal_area": 100}}


# Parcel 1 first (the bug), requested 106 later, plus same parcel in
# another block and a string-typed parcel number.
MIXED = {"type": "FeatureCollection", "totalFeatures": 4, "features": [
    feat(6904, 1), feat(6904, 106), feat(9999, 106), feat(6904, "106"),
]}


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def upstream_with(doc):
    body = json.dumps(doc).encode()
    return server.Upstream(opener=lambda req, timeout=None: FakeResponse(body))


class ServerPostFilterTest(unittest.TestCase):
    def test_gush_parcel_returns_only_requested(self):
        body, _ = server.wfs_query(
            {"gush": ["6904"], "parcel": ["106"]}, upstream_with(MIXED))
        doc = json.loads(body)
        got = [(f["properties"]["gush_num"], str(f["properties"]["parcel"]))
               for f in doc["features"]]
        self.assertEqual(got, [(6904, "106"), (6904, "106")])
        if "totalFeatures" in doc:
            self.assertEqual(doc["totalFeatures"], len(doc["features"]))

    def test_no_match_is_empty_not_wrong_parcel(self):
        body, _ = server.wfs_query(
            {"gush": ["6904"], "parcel": ["555"]}, upstream_with(MIXED))
        self.assertEqual(json.loads(body)["features"], [])

    def test_gush_only_drops_other_blocks(self):
        body, _ = server.wfs_query({"gush": ["6904"]}, upstream_with(MIXED))
        gushes = {f["properties"]["gush_num"] for f in json.loads(body)["features"]}
        self.assertEqual(gushes, {6904})

    def test_bbox_path_untouched(self):
        body, _ = server.wfs_query(
            {"bbox": ["34.77,32.06,34.79,32.08"]}, upstream_with(MIXED))
        self.assertEqual(len(json.loads(body)["features"]), 4)


class ClientPostFilterTest(unittest.TestCase):
    def test_lookup_filters_before_showing(self):
        start = HTML.index("async function lookupParcel")
        seg = HTML[start:HTML.index("function renderPlaceResults", start)]
        self.assertIn(".filter(", seg)
        self.assertLess(seg.index(".filter("), seg.index("showParcel(features[0]"))
        # Numeric compare against requested parcel, honest notFound.
        self.assertRegex(seg, r"Number\([^)]*parcel[^)]*\)\s*!==\s*Number\(parcel\)")
        self.assertIn('showMessage("notFound")', seg)


if __name__ == "__main__":
    unittest.main()
