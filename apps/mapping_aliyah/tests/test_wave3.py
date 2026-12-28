"""Wave 3: municipal elections, new-olim flow, runtime overlay, refresh guards."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mapdata  # noqa: E402


def _extra(tmp_path, files):
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data, ensure_ascii=False))
    return mapdata.load_extra(tmp_path, overlay_dir=False)


MUNICIPAL = {
    "meta": {"title": "x"},
    "authorities": {
        "3000": {
            "authority_code": "3000", "name_he": "ירושלים", "type_he": "עירייה",
            "town_codes": ["3000"], "election_date": "2024-02-27",
            "gazette_issues": [12164],
            "mayor": {"rounds": [{"round": 1, "date": "2024-02-27",
                                  "candidates": [], "voters": 10,
                                  "valid": 9, "invalid": 1}],
                      "winner_he": "ליאון משה", "unopposed": False},
            "council": {"lists": [
                {"letters": "א", "name_he": "List A", "votes": 5, "seats": 2},
                {"letters": "ב", "name_he": "List B", "votes": 4, "seats": 1}],
                "voters": 10, "valid": 9, "invalid": 1, "seats_total": 3},
            "derived": {"mayor_winner_he": "ליאון משה",
                        "mayor_winner_votes": 6,
                        "mayor_winner_share_pcnt": 66.7,
                        "winning_list_he": "List A",
                        "winning_list_letters": "א",
                        "winning_list_votes": 5, "winning_list_seats": 2},
            "validation_flags": ["totals disagree"],
        },
        "5526": {
            "authority_code": "5526", "name_he": "מטה יהודה",
            "type_he": "מועצה אזורית", "town_codes": ["10", "27"],
            "election_date": "2024-02-27", "gazette_issues": [12169],
            "regional_head": {"winner_he": "כהן אבישי", "unopposed": False,
                              "votes_published_in_gazette": False},
            "validation_flags": [],
        },
        "1304": {
            "authority_code": "1304", "name_he": "שוהם",
            "type_he": "מועצה מקומית", "town_codes": ["1304"],
            "election_date": "2024-02-27", "gazette_issues": [12188],
            "correction_notices_unapplied": [12402],
            "mayor": {"rounds": [], "winner_he": "דפנה", "unopposed": True},
            "council": {"lists": [{"letters": "פז", "name_he": "שוהם שלנו",
                                   "votes": 5, "seats": 3}],
                        "seats_total": 13},
            "validation_flags": [],
        },
    },
    "unmatched": [],
}

OLIM = {
    "meta": {},
    "national": {
        "arrivals_by_year": {str(y): 100 for y in range(2015, 2026)},
        "origin_country_2015_2025": {"russia": 550, "usa": 110},
    },
    "towns": {
        "5000": {"arrivals_2015_2025": 110, "arrivals_2022_2025": 40,
                 "by_year": {"2025": 10},
                 "origin_country_2015_2025": {"russia": 55, "other": 55},
                 "ministry_table_2014_2023": {"arrivals_2014_2023": 999}},
        "11": {"arrivals_2015_2025": 5, "arrivals_2022_2025": None,
               "by_year": {"2025": None},
               "origin_country_2015_2025": {"other": 5}},
    },
}


def _attach(extra, keys):
    collection = {"features": [{"properties": {"key": k}} for k in keys]}
    mapdata._attach_extra(collection, extra)
    return {f["properties"]["key"]: f["properties"]
            for f in collection["features"]}


def test_municipal_attach_authority_wide_and_regional_name_only(tmp_path):
    extra = _extra(tmp_path, {"municipal.json": MUNICIPAL})
    props = _attach(extra, ["cbs-3000", "cbs-10", "cbs-1304", "cbs-9999",
                            "osm-node-1"])
    jerusalem = props["cbs-3000"]
    assert jerusalem["municipal_mayor_winner_he"] == "ליאון משה"
    assert jerusalem["municipal_mayor_winner_votes"] == 6
    assert jerusalem["municipal_winning_list_he"] == "List A"
    assert "authority-wide" in jerusalem["municipal_scope_text"]
    assert "internally inconsistent" in jerusalem["municipal_note_text"]
    assert "12164" in jerusalem["municipal_source_text"]
    village = props["cbs-10"]  # regional-council town: council result, labelled
    assert village["municipal_mayor_winner_he"] == "כהן אבישי"
    assert "regional council" in village["municipal_scope_text"]
    assert "not this village's own" in village["municipal_scope_text"]
    assert "no vote counts" in village["municipal_mayor_how_text"]
    assert "municipal_mayor_winner_votes" not in village
    shoham = props["cbs-1304"]
    assert "12402" in shoham["municipal_note_text"]
    assert "not applied" in shoham["municipal_note_text"]
    assert "Declared unopposed" in shoham["municipal_mayor_how_text"]
    missing = props["cbs-9999"]
    assert "municipal_authority_code" not in missing
    assert "Blank is not zero" in missing["municipal_note_text"]
    assert "municipal_note_text" not in props["osm-node-1"]


def test_municipal_runoff_and_single_candidate_labels():
    base = {"authority_code": "1", "name_he": "x", "type_he": "עירייה",
            "town_codes": ["1"], "election_date": "2024-02-27",
            "gazette_issues": [1], "validation_flags": []}
    runoff = {**base, "mayor": {"rounds": [
        {"round": 1, "date": "2024-02-27"},
        {"round": 2, "date": "2024-03-10", "voters": 5, "valid": 5,
         "invalid": 0}], "winner_he": "w", "unopposed": False}}
    out = mapdata._derive_municipal(runoff)
    assert out["municipal_mayor_how_text"] == "Decided in a runoff, 2024-03-10"
    single = {**base, "mayor": {"rounds": [
        {"round": 1, "date": "2024-02-27", "against_votes": 7,
         "voters": 10, "valid": 9, "invalid": 1}],
        "winner_he": "w", "unopposed": True}}
    out = mapdata._derive_municipal(single)
    assert "Single candidate" in out["municipal_mayor_how_text"]
    assert "7 against" in out["municipal_mayor_how_text"]


def test_olim_attach_share_origin_and_absence_not_zero(tmp_path):
    extra = _extra(tmp_path, {"olim.json": OLIM})
    assert extra["national"]["olim_arrivals_2015_2025"] == 1100
    props = _attach(extra, ["cbs-5000", "cbs-11", "cbs-9999"])
    tlv = props["cbs-5000"]
    assert tlv["olim_arrivals_2015_2025"] == 110
    assert tlv["olim_share_israel_2015_2025_pcnt"] == 10.0
    assert tlv["olim_origin_russia_pcnt"] == 50.0
    # Ministry 2014-2023 block is never a card field.
    assert not any("ministry" in k or "2014" in k for k in tlv)
    small = props["cbs-11"]
    assert "olim_arrivals_2025" not in small  # suppressed, not zero
    assert "suppressed" in small["olim_note_text"]
    absent = props["cbs-9999"]
    assert "olim_arrivals_2015_2025" not in absent
    assert "never zero" in absent["olim_note_text"]
    rows = mapdata.grouped_card_rows(tlv, extra["national"])
    olim_rows = [r for g, rs in rows.items() if "New olim" in g for r in rs]
    assert ("Olim who first settled here, 2015–2025", "110", "1,100") in olim_rows


def test_no_new_colour_measures_for_municipal_or_olim():
    cols = {col for _, col, _ in mapdata.MEASURES.values() if col}
    assert not any(c.startswith(("municipal_", "olim_")) for c in cols)
    assert len(mapdata.MEASURES) == 53  # 'foreigners' removed: card/compare only


def _planning(plans=40000, towns=600, generated="2026-12-28"):
    return {"meta": {"generated": generated,
                     "source": {"licence_id": "cc-by"},
                     "coverage": {"plans_total": plans,
                                  "plans_matched_to_town": plans - 100,
                                  "towns_with_plans": 924,
                                  "latest_plan_update_in_source": "2026-12-27"}},
            "towns": {str(i): {"plans_total": 1,
                              "residential_designation_plans": 1}
                      for i in range(towns)}}


def test_overlay_precedence_and_bad_overlay_fallback(tmp_path):
    shipped, overlay = tmp_path / "shipped", tmp_path / "overlay"
    shipped.mkdir(); overlay.mkdir()
    (shipped / "planning.json").write_text(json.dumps(_planning()))
    (overlay / "planning.json").write_text(
        json.dumps(_planning(plans=41000, generated="2027-01-04")))
    extra = mapdata.load_extra(shipped, overlay_dir=overlay)
    assert extra["meta"]["planning"]["_served_from"] == "runtime overlay"
    assert extra["meta"]["planning"]["coverage"]["plans_total"] == 41000
    # Corrupt / collapsed overlay falls back to shipped, never blanks.
    (overlay / "planning.json").write_text("{not json")
    extra = mapdata.load_extra(shipped, overlay_dir=overlay)
    assert extra["meta"]["planning"]["_served_from"] == "shipped"
    (overlay / "planning.json").write_text(json.dumps(_planning(towns=3)))
    extra = mapdata.load_extra(shipped, overlay_dir=overlay)
    assert extra["meta"]["planning"]["coverage"]["plans_total"] == 40000
    # No overlay at all: shipped.
    extra = mapdata.load_extra(shipped, overlay_dir=tmp_path / "none")
    assert extra["meta"]["planning"]["_served_from"] == "shipped"
    # Stale overlay must not mask fresher shipped data after a deploy.
    (overlay / "planning.json").write_text(
        json.dumps(_planning(plans=41000, generated="2026-12-01")))
    extra = mapdata.load_extra(shipped, overlay_dir=overlay)
    assert extra["meta"]["planning"]["_served_from"] == "shipped"
    assert extra["meta"]["planning"]["coverage"]["plans_total"] == 40000
    # Shape-valid counts but hollow town records: shipped wins.
    hollow = _planning(plans=41000, generated="2027-01-04")
    hollow["towns"] = {str(i): {} for i in range(600)}
    (overlay / "planning.json").write_text(json.dumps(hollow))
    extra = mapdata.load_extra(shipped, overlay_dir=overlay)
    assert extra["meta"]["planning"]["_served_from"] == "shipped"


def test_catalogue_vintage_from_meta_and_overdue_flag():
    extra = {"meta": {
        "planning": _planning(generated="2026-12-28")["meta"],
        "education_dira_air": {"sources": [
            {"id": "mosdot_edu", "pull_date": "2026-12-28",
             "dataset_modified": "2026-10-05", "coverage": "cov-edu"},
            {"id": "dira_lotteries", "pull_date": "2026-12-28",
             "dataset_modified": "2026-12-27", "coverage": "cov-dira"},
            {"id": "air_stations", "pull_date": "2026-12-28",
             "dataset_modified": "2024-04-01", "coverage": "cov-air"}]}}}
    fresh = {r["name"]: r for r in mapdata.load_catalogue(
        extra=extra, today=date(2027, 1, 5))}
    xplan = next(r for n, r in fresh.items() if n.startswith("iplan"))
    assert "pulled 2026-12-28" in xplan["vintage"]
    assert "OVERDUE" not in xplan["vintage"]
    assert "40,000 plans" in xplan["coverage"]
    edu = next(r for n, r in fresh.items() if n.startswith("Education inst"))
    assert edu["vintage"] == "Resource modified 2026-10-05; pulled 2026-12-28"
    assert edu["coverage"] == "cov-edu"
    stale = {r["name"]: r for r in mapdata.load_catalogue(
        extra=extra, today=date(2027, 2, 1))}
    for prefix in ("iplan", "Education inst", "Dira", "Air-quality"):
        row = next(r for n, r in stale.items() if n.startswith(prefix))
        assert "REFRESH OVERDUE" in row["vintage"], prefix
    # A successful weekly check that found no change publishes nothing,
    # so the pull date ages; last_success must clear the overdue flag.
    extra["meta"]["planning"]["_refresh_last_success"] = "2027-01-30"
    extra["meta"]["education_dira_air"]["_refresh_last_success"] = "2027-01-30"
    checked = {r["name"]: r for r in mapdata.load_catalogue(
        extra=extra, today=date(2027, 2, 1))}
    for prefix in ("iplan", "Education inst", "Dira", "Air-quality"):
        row = next(r for n, r in checked.items() if n.startswith(prefix))
        assert "OVERDUE" not in row["vintage"], prefix


def test_shipped_wave3_data_spot_checks():
    extra = mapdata.load_extra(overlay_dir=False)
    assert extra["meta"]["municipal"]["coverage"]["authorities"] == 219
    assert extra["meta"]["olim"]["join_quality"]["matched_olim"] == 383699
    assert extra["towns"]["5000"]["arrivals_2015_2025"] == 47227
    # No curated merged-name alias: יהוד stays unmatched, so Yehud-Monoson
    # (9400) has only the Ministry-table block, no 2015-2025 flow row.
    assert "arrivals_2015_2025" not in extra["towns"]["9400"]
    assert extra["meta"]["olim"]["towns_published"] == 484
    assert extra["meta"]["olim"]["towns_with_flow_2015_2025"] == 469
    # Winner names carry no signature-date fragments or underscores.
    municipal = json.loads(
        (ROOT / "data" / "extra" / "municipal.json").read_text(
            encoding="utf-8"))
    for authority in municipal["authorities"].values():
        for holder in (authority.get("mayor") or {},
                       authority.get("regional_head") or {}):
            winner = holder.get("winner_he") or ""
            assert "באדר" not in winner and "_" not in winner, winner
    catalogue = mapdata.load_catalogue(extra=extra)
    assert len(catalogue) == 45
    assert sum(r["status"] == "live" for r in catalogue) == 28
    names = [r["name"] for r in catalogue]
    assert any(n.startswith("Local election results 2024") for n in names)
    assert any(n.startswith("Ministry of Aliyah new-olim arrivals")
               for n in names)
    assert not any("microdata 2020" in n for n in names)
    # Held data stays absent from the new files.
    for name in ("municipal.json", "olim.json"):
        blob = (ROOT / "data" / "extra" / name).read_text(encoding="utf-8")
        assert "fx_ils_per_unit" not in blob


def _check_staged(tmp_path, staged, shipped_name="planning.json",
                  shipped=None):
    """Run refresh_mapping.sh --check-staged against tmp staging/runtime."""
    base = tmp_path / "run-data"
    (base / "staging").mkdir(parents=True)
    (base / "extra").mkdir()
    repo = tmp_path / "repo"
    extra_dir = repo / "apps" / "mapping_aliyah" / "data" / "extra"
    extra_dir.mkdir(parents=True)
    (base / "staging" / shipped_name).write_text(json.dumps(staged))
    (extra_dir / shipped_name).write_text(json.dumps(shipped or staged))
    env = {**os.environ,
           "MAPPING_REFRESH_REPO": str(repo),
           "MAPPING_REFRESH_BASE": str(base),
           "MAPPING_REFRESH_LOG_DIR": str(tmp_path / "logs"),
           "PYTHON": sys.executable}
    return subprocess.run(
        ["bash", str(ROOT / "ops" / "refresh_mapping.sh"),
         "--check-staged", shipped_name],
        capture_output=True, text=True, env=env, timeout=60)


def test_refresh_delta_guard_refusals_and_unchanged(tmp_path):
    shipped = _planning()
    # Identical except generated date: unchanged (3), no publish/restart.
    same = _planning(generated="2027-01-04")
    result = _check_staged(tmp_path / "a", same, shipped=shipped)
    assert result.returncode == 3, result.stdout + result.stderr
    # Plans shrink >2%: refusal (1).
    shrunk = _planning(plans=30000)
    result = _check_staged(tmp_path / "b", shrunk, shipped=shipped)
    assert result.returncode == 1
    assert "guard refusal" in result.stdout
    # Licence drift: refusal.
    drifted = _planning(plans=41000)
    drifted["meta"]["source"]["licence_id"] = "other-open"
    result = _check_staged(tmp_path / "c", drifted, shipped=shipped)
    assert result.returncode == 1
    assert "licence" in result.stdout
    # Genuine growth: publish (0).
    grown = _planning(plans=41000)
    grown["towns"]["9999"] = {"plans_total": 5,
                              "residential_designation_plans": 1}
    result = _check_staged(tmp_path / "d", grown, shipped=shipped)
    assert result.returncode == 0, result.stdout + result.stderr


def test_refresh_education_guard_refusals(tmp_path):
    def edu(dira=2351, joined=34841, stations=148, licence="notspecified"):
        return {"meta": {"built": "2027-01-04",
                         "stats": {"dira_lotteries_joined": dira,
                                   "education": {"joined_rows": joined},
                                   "air_stations": stations},
                         "sources": [{"id": "mosdot_edu",
                                      "ckan_license_id": licence,
                                      "pull_date": "2027-01-04"}]},
                "towns": {}}
    shipped = edu()
    result = _check_staged(tmp_path / "a", edu(dira=2000),
                           shipped_name="education_dira_air.json",
                           shipped=shipped)
    assert result.returncode == 1  # Dira history never shrinks
    result = _check_staged(tmp_path / "b", edu(licence="cc-by"),
                           shipped_name="education_dira_air.json",
                           shipped=shipped)
    assert result.returncode == 1  # licence change needs human review
    assert "licence" in result.stdout
