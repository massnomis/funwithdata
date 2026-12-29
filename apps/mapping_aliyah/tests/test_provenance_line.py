"""The boundary-provenance line: held file named, build stamp, version unknown."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mapdata  # noqa: E402


def test_boundaries_provenance_names_file_build_stamp_unknown_version():
    prov = mapdata.boundaries_provenance()
    assert prov["source"] == "file"
    assert prov["version"] is None
    assert prov["as_of"]  # the gzip build stamp of the held file
    assert "הקובץ המקומי" in prov["line_he"]
    assert "הקובץ נבנה ב־" in prov["line_he"]
    assert "גרסת הגבולות אינה ידועה" in prov["line_he"]


def test_boundaries_provenance_missing_file_is_honest(tmp_path):
    prov = mapdata.boundaries_provenance(tmp_path / "absent.geojson.gz")
    assert prov["as_of"] is None
    assert "תאריך העדכון אינו ידוע" in prov["line_he"]
