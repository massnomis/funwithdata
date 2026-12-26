"""Offline tests for the CDN drift check in ops/deps/audit_deps.py.

Run: python3 -m pytest ops/deps/tests -q   (no network, no installs)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_deps  # noqa: E402


def make_repo(tmp_path, html, manifest_libs, pins):
    (tmp_path / "index.html").write_text(html, encoding="utf-8")
    manifest = tmp_path / "cdn-manifest.json"
    manifest.write_text(json.dumps({"libraries": manifest_libs}), encoding="utf-8")
    package = tmp_path / "package.json"
    package.write_text(json.dumps({"dependencies": pins}), encoding="utf-8")
    return manifest, package


LEAFLET = {
    "name": "leaflet",
    "version": "1.9.4",
    "assets": [
        {"url": "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
         "sri": "sha384-abc"}
    ],
}
GOOD_HTML = (
    '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" '
    'integrity="sha384-abc" crossorigin="anonymous"></script>'
)


def test_matching_html_manifest_and_pin_is_clean(tmp_path):
    manifest, package = make_repo(tmp_path, GOOD_HTML, [LEAFLET],
                                  {"leaflet": "1.9.4"})
    assert audit_deps.check_cdn(tmp_path, manifest, package) == []


def test_version_drift_is_flagged(tmp_path):
    html = GOOD_HTML.replace("1.9.4", "1.9.3")
    manifest, package = make_repo(tmp_path, html, [LEAFLET], {"leaflet": "1.9.4"})
    problems = audit_deps.check_cdn(tmp_path, manifest, package)
    assert any("loads 1.9.3" in p for p in problems)


def test_missing_sri_is_flagged(tmp_path):
    html = '<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>'
    manifest, package = make_repo(tmp_path, html, [LEAFLET], {"leaflet": "1.9.4"})
    problems = audit_deps.check_cdn(tmp_path, manifest, package)
    assert any("SRI" in p for p in problems)


def test_unlisted_cdn_library_is_flagged(tmp_path):
    html = GOOD_HTML + (
        '<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/'
        'chart.umd.min.js"></script>'
    )
    manifest, package = make_repo(tmp_path, html, [LEAFLET], {"leaflet": "1.9.4"})
    problems = audit_deps.check_cdn(tmp_path, manifest, package)
    assert any("chart.js" in p and "missing" in p for p in problems)


def test_stale_manifest_entry_and_pin_mismatch_are_flagged(tmp_path):
    manifest, package = make_repo(tmp_path, "<html></html>", [LEAFLET],
                                  {"leaflet": "1.9.3"})
    problems = audit_deps.check_cdn(tmp_path, manifest, package)
    assert any("no HTML" in p for p in problems)
    assert any("pins '1.9.3'" in p for p in problems)


def test_real_repo_manifest_matches_html():
    """The committed manifest must describe the committed HTML."""
    assert audit_deps.check_cdn() == []
