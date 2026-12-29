"""The shared plain-Hebrew provenance line: source, as-of, stale/missing.

Wording only; every value comes from the caller. Unknowns say unknown.
"""

from __future__ import annotations

from shared import provenance as P


def test_core_fresh_line():
    line = P.provenance_line_he("core", "2026-12-28T10:00:00+02:00", "fresh")
    assert line == (
        "מקור גבולות היישובים: השרת המשותף · נכון ל־28/12/2026 · מעודכן"
        " · גרסת הגבולות אינה ידועה"
    )


def test_each_served_from_token_has_plain_words():
    assert "הקובץ המקומי" in P.provenance_line_he("file")
    assert "הקובץ המקומי" in P.provenance_line_he("shadow-file")
    assert "השלמות מהקובץ המקומי" in P.provenance_line_he("core+file-fill")
    assert "עותק שמור" in P.provenance_line_he("last-good", "2026-12-20", "stale")
    assert "אינו מעודכן" in P.provenance_line_he("last-good", "2026-12-20", "stale")


def test_missing_and_unreadable_dates_say_unknown_never_invented():
    for bad in (None, "", "not-a-date", "2026-12-28T10:00:00", 12345):
        assert "תאריך העדכון אינו ידוע" in P.provenance_line_he("core", bad, "fresh")


def test_unknown_source_and_status_make_no_claim():
    line = P.provenance_line_he(None, None, "banana")
    assert "לא ידוע" in line
    assert "מעודכן" not in line.replace("תאריך העדכון אינו ידוע", "")


def test_named_source_is_shown_as_given():
    assert "OpenStreetMap" in P.provenance_line_he("OpenStreetMap", "2026-12-01")


def test_date_is_the_israel_day_not_the_utc_day():
    # 23:30 UTC on the 28th is already the 29th in Israel.
    assert "29/12/2026" in P.provenance_line_he("core", "2026-12-28T23:30:00Z")


def test_html_is_rtl_and_escaped():
    out = P.provenance_html_he("<script>", "2026-12-28", "late")
    assert out.startswith('<span lang="he" dir="rtl">')
    assert "<script>" not in out
    assert "מתעכב מעט" in out


def test_from_meta_prefers_source_time_and_keeps_status():
    prov = P.from_meta(
        {
            "source": "osm-import",
            "source_time": "2026-12-21T00:00:00+02:00",
            "fetched_at": "2026-12-28T00:00:00+02:00",
            "published_at": "2026-12-28T01:00:00+02:00",
            "status": "late",
        },
        served_from="core",
    )
    assert prov["source"] == "core"
    assert prov["as_of"] == "2026-12-21T00:00:00+02:00"
    assert prov["status"] == "late"
    assert "21/12/2026" in prov["line_he"]


def test_from_meta_malformed_envelope_is_honest_not_an_exception():
    for meta in (None, {}, {"status": "banana", "source_time": "junk"}, "nope"):
        prov = P.from_meta(meta, served_from="file")
        assert prov["as_of"] is None
        assert prov["status"] is None
        assert "תאריך העדכון אינו ידוע" in prov["line_he"]


def test_boundary_version_shown_when_known_unknown_when_not():
    assert "גרסה 2026-12" in P.provenance_line_he(
        "core", "2026-12-28", "fresh", version="2026-12"
    )
    for bad in (None, "", "  ", 1.5, ["x"]):
        assert "גרסת הגבולות אינה ידועה" in P.provenance_line_he(
            "core", "2026-12-28", "fresh", version=bad
        )


def test_built_stamp_is_worded_as_a_build_not_an_as_of():
    line = P.provenance_line_he("file", "2026-12-20", None, as_of_kind="built")
    assert "הקובץ נבנה ב־20/12/2026" in line
    assert "נכון ל־" not in line


def test_from_meta_carries_version_only_when_present():
    prov = P.from_meta(
        {"status": "fresh", "source_time": "2026-12-21", "dataset_version": "v7"},
        served_from="core",
    )
    assert prov["version"] == "v7"
    assert "גרסה v7" in prov["line_he"]
    prov = P.from_meta({"status": "fresh"}, served_from="core")
    assert prov["version"] is None
    assert "גרסת הגבולות אינה ידועה" in prov["line_he"]
