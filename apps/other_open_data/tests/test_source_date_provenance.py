"""Source-date honesty, cache-claim drift guard, licence-line completeness.

Fixtures only — no live API is called. The point: "Checked" (our fetch
time) must never be the only date on a tab; the payload's own date is
shown when it has one, and its absence is stated when it does not.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import provenance  # noqa: E402

APP = (ROOT / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------- fixture dates

def test_latest_date_picks_newest_and_formats():
    assert provenance.latest_date(
        ["2026-12-27T08:00:00", "2026-12-28T09:30:00", None, ""]) == "2026-12-28 09:30"
    assert provenance.latest_date(["2026-12-01", "2026-12-28"]) == "2026-12-28"
    assert provenance.latest_date(["2026-12-28T00:00:00Z"]) == "2026-12-28"


def test_latest_date_never_guesses():
    # Missing, malformed, bare years and non-dates yield None, not a guess.
    assert provenance.latest_date([]) is None
    assert provenance.latest_date([None, "", "soon", "28/12/2026", 2026]) is None
    assert provenance.latest_date(["2026-13-40T99:99:99"]) is None


def test_latest_in_records_ckan_fixture():
    records = [
        {"title": "a", "metadata_modified": "2026-12-20T10:00:00.123456"},
        {"title": "b", "metadata_modified": "2026-12-28T07:15:00"},
        {"title": "c"},  # no date field at all
        "not-a-dict",
    ]
    assert provenance.latest_in_records(records, ["metadata_modified"]) == "2026-12-28 07:15"
    assert provenance.latest_in_records([{"title": "c"}], ["metadata_modified"]) is None
    assert provenance.latest_in_records(None, ["metadata_modified"]) is None


def test_source_date_label_always_present():
    assert provenance.source_date_label("latest update 2026-12-28") == \
        "Source date: latest update 2026-12-28"
    assert provenance.source_date_label(None) == \
        "Source date: not provided by source"


# ------------------------------------------------- cache claim cannot drift

def test_cache_caption_derives_from_real_ttl():
    assert provenance.CACHE_TTL_SECONDS == 900
    assert provenance.cache_note() == "cached ≤15 min"
    # Both fetchers use the constant; no caption restates the window.
    assert APP.count("ttl=provenance.CACHE_TTL_SECONDS") == 2
    assert "ttl=900" not in APP
    assert "≤15" not in APP
    assert APP.count("provenance.cache_note()") >= 4


# --------------------------------------- every live tab labels its source

def _tab_functions():
    tree = ast.parse(APP)
    return {node.name: node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("tab_")}


def test_every_live_tab_has_source_licence_checked_line():
    # Overview/Verdicts are not live-source tabs (own session marks).
    exempt = {"tab_overview", "tab_verdicts"}
    for name, node in _tab_functions().items():
        if name in exempt:
            continue
        called = {c.func.id for c in ast.walk(node)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert called & {"source_line", "ckan_tab"}, f"{name} has no source line"


def test_source_line_always_prints_source_date_fragment():
    body = APP.split("def source_line(", 1)[1].split("\n_dl_counter", 1)[0]
    assert "provenance.source_date_label(source_date)" in body
    assert "Licence:" in body and "Checked" in body


def test_tabs_with_payload_dates_pass_them_through():
    # Each of these payloads carries its own date; the tab must surface
    # it (or the explicit not-provided label when extraction finds none).
    for marker in ("metadata_modified", "CHPTOL", "synced_at", "lastUpdate",
                   "latest index month", "forecast days", "latest budget year"):
        assert marker in APP, marker
    assert APP.count("provenance.latest_in_records") >= 6


def test_unclear_licences_stay_labelled_and_ungated_downloads_absent():
    # Licence-unclear tabs must say so on the source line itself.
    for phrase in ("per-dataset (check each row",
                   "confirm data licence with Hasadna",
                   "data licence unstated",
                   "no named bulk licence found",
                   "no licence stated on the listing",
                   "no licence field — link-outs only"):
        assert phrase in APP, phrase
    # And none of those phrases may enter the clear-licence allowlist.
    block = APP.split("CLEAR_LICENCE_FRAGMENTS = (", 1)[1].split(")", 1)[0]
    for unclear in ("per-dataset", "confirm", "unstated", "no named",
                    "no licence", "unofficial"):
        assert unclear not in block
