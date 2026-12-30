"""Load the built GeoJSON and slice it for the app. No Streamlit here."""

from __future__ import annotations

import gzip
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from eras import ERAS, UNDATED, rgb

DATA = Path(__file__).resolve().parent / "data" / "localities.geojson.gz"
TOWN_INFO = Path(__file__).resolve().parent / "data" / "cbs_town_info.json"
EXTRA_DIR = Path(__file__).resolve().parent / "data" / "extra"
CATALOGUE = Path(__file__).resolve().parent / "data" / "catalogue.json"
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import provenance, shape_version, towns
except ImportError:  # no shared package: no shadow compare, the file is read
    provenance = None
    shape_version = None
    towns = None

# The slider's floor. Anything founded earlier counts as this year.
FIRST_YEAR = 1800

# Canonical green -> red ramp, solid fills. Valence measures use it with a
# stated direction (see MEASURE_DIRECTION); neutral measures keep a solid
# single-hue blue ramp labelled low -> high (stated exception: no invented
# valence). Founding eras keep their blue ramp at opacity 1.
CANONICAL_RAMP = ("#0f7a45", "#8cc63f", "#f2c14e", "#ef8a4c", "#d63b3b")
NEUTRAL_RAMP = (
    "#1d4f94",
    "#2763b5",
    "#2f78d2",
    "#4a8ee0",
    "#63a1ea",
    "#7db3f1",
    "#97c5f7",
    "#b1d6fb",
    "#cbe6ff",
    "#e6f3ff",
)


def _ramp_hex(stops, n: int) -> tuple[str, ...]:
    """``n`` evenly spaced solid colours along ``stops``."""
    rgb_stops = [rgb(h) for h in stops]
    out = []
    for k in range(n):
        t = k / (n - 1) * (len(rgb_stops) - 1)
        i = min(int(t), len(rgb_stops) - 2)
        f = t - i
        c = [round(a + (b - a) * f) for a, b in zip(rgb_stops[i], rgb_stops[i + 1], strict=True)]
        out.append("#%02x%02x%02x" % tuple(c))
    return tuple(out)


# Socioeconomic cluster 1 (lowest) .. 10 (highest): higher = green, lower = red.
SOCIO_RAMP = _ramp_hex(tuple(reversed(CANONICAL_RAMP)), 10)
NO_DATA = "#8a8a8a"  # solid grey: no data
# The built data bakes in colours from an older palette; the era label picks the current one.
ERA_FILL = {e.label: rgb(e.hex) for e in (*ERAS, UNDATED)}


def built_at(path: Path = DATA) -> datetime:
    """When the data file was built, from the time gzip stamps inside it.

    The file's own mtime is only the date of the last checkout or copy."""
    with path.open("rb") as f:
        stamp = int.from_bytes(f.read(8)[4:8], "little")
    return datetime.fromtimestamp(stamp or path.stat().st_mtime, ZoneInfo("Asia/Jerusalem"))


def boundaries_provenance(path: Path = DATA) -> dict:
    """Where the drawn locality outlines came from, for the page caption.

    The outlines are baked into the held localities file; core towns are
    shadow-compared only and never serve this map, so the line names
    the file. The date is the file's build stamp, worded as a build
    stamp — the boundary vintage itself is not recorded. The version
    is the file's content hash (sidecar written at build time, verified
    against the bytes; see shared/shape_version.py), labelled as a
    hash rather than invented as an upstream vintage.
    """
    try:
        as_of: str | None = built_at(path).isoformat()
    except OSError:
        as_of = None
    version = None
    if shape_version is not None:
        found = shape_version.file_version(path)
        if found is not None:
            version = found["version"]
    if provenance is not None:
        line = provenance.provenance_line_he(
            "file", as_of, None, version=version, as_of_kind="built"
        )
    elif as_of:
        line = (
            "מקור גבולות היישובים: הקובץ המקומי · הקובץ נבנה ב־"
            f"{datetime.fromisoformat(as_of):%d/%m/%Y} · "
            + (f"גרסה {version}" if version else "גרסת הגבולות אינה ידועה")
        )
    else:
        line = (
            "מקור גבולות היישובים: הקובץ המקומי · תאריך העדכון אינו ידוע"
            " · " + (f"גרסה {version}" if version else "גרסת הגבולות אינה ידועה")
        )
    return {
        "source": "file",
        "as_of": as_of,
        "status": None,
        "version": version,
        "line_he": line,
    }


def _read(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


DISTRICT_EN = {
    "ירושלים": "Jerusalem",
    "הצפון": "Northern",
    "חיפה": "Haifa",
    "המרכז": "Central",
    "תל אביב": "Tel Aviv",
    "הדרום": "Southern",
    "אזור יהודה ושומרון": "Judea and Samaria",
}
SUBDISTRICT_EN = {
    "ירושלים": "Jerusalem", "צפת": "Safed", "כנרת": "Kinneret", "יזרעאל": "Yizre'el",
    "עכו": "Akko", "גולן": "Golan", "חיפה": "Haifa", "חדרה": "Hadera",
    "השרון": "HaSharon", "פתח תקווה": "Petah Tikva", "רמלה": "Ramla",
    "רחובות": "Rehovot", "תל אביב": "Tel Aviv", "אשקלון": "Ashkelon",
    "באר שבע": "Be'er Sheva", "שכם": "Nablus", "טול כרם": "Tulkarm",
    "ראמאללה": "Ramallah", "ירדן-יריחו": "Jordan Valley–Jericho",
    "בית לחם": "Bethlehem", "חברון": "Hebron", "ג'נין": "Jenin",
}


def load_town_info(path: Path = TOWN_INFO) -> dict:
    """Rich CBS facts keyed by locality code (tools/build_town_info.py).

    Missing file means the map still works with founding-era facts only."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"meta": {}, "towns": {}}
    if not isinstance(data, dict) or not isinstance(data.get("towns"), dict):
        return {"meta": {}, "towns": {}}
    if not isinstance(data.get("meta"), dict):
        data["meta"] = {}
    data["towns"] = {k: v for k, v in data["towns"].items() if isinstance(v, dict)}
    return data


# Census fields the hover card, place card, table or colour measures show.
SHOWN_CENSUS_FIELDS = (
    "change_since_2008_pcnt", "age_median", "age_0_19_pcnt", "age_65_plus_pcnt",
    "household_size_avg", "households_children_0_5_pcnt", "children_born_avg",
    "academic_degree_pcnt", "worked_past_year_pcnt", "work_outside_locality_pcnt",
    "employee_median_annual_wage", "own_home_pcnt", "rent_home_pcnt",
    "households_no_car_pcnt",
)


def _attach_town_info(collection: dict, info: dict) -> dict:
    """Merge cbs_town_info into feature properties, flat, by cbs-<code> key.

    Census fields keep their names; district/subdistrict gain English labels
    beside the Hebrew. Palestinian (osm-) places have no CBS code and are
    left untouched — blank means CBS does not publish it, never a guess."""
    towns = info.get("towns") or {}
    for feature in collection["features"]:
        props = feature["properties"]
        key = str(props.get("key") or "")
        town = towns.get(key[4:]) if key.startswith("cbs-") else None
        if not town:
            continue
        if town.get("district_he"):
            props["district"] = DISTRICT_EN.get(town["district_he"], town["district_he"])
            props["district_he"] = town["district_he"]
        if town.get("subdistrict_he"):
            props["subdistrict"] = SUBDISTRICT_EN.get(
                town["subdistrict_he"], town["subdistrict_he"]
            )
            props["subdistrict_he"] = town["subdistrict_he"]
        if town.get("elevation_m") is not None:
            props["elevation_m"] = town["elevation_m"]
        # Only fields the UI shows are attached; anything else in the file
        # stays out of the payload sent to visitors.
        census = town.get("census_2022")
        if isinstance(census, dict):
            for name in SHOWN_CENSUS_FIELDS:
                if census.get(name) is not None and name not in props:
                    props[name] = census[name]
    return collection


# Extra town facts beyond the census card, one committed JSON per theme in
# data/extra/ (tools/build_*.py rebuild them). Each file:
# {"meta": {...sources...}, "towns": {cbs_code: {field: value}},
#  "points": {layer: [{name, lat, lon, ...}]}, "national": {field: value}}
# Only fields listed in EXTRA_FIELDS are attached to map features, so a
# builder can carry provenance fields without bloating the visitor payload.
EXTRA_FIELDS: tuple[str, ...] = (
    # demographics (tools/build_demographics.py)
    "pop_density", "sex_ratio_m_per_100f", "institutional_residents_pcnt",
    "foreigners_pcnt", "age_20_64_pcnt", "dependency_ratio", "age_median_male",
    "age_median_female", "married_18_34_pcnt", "married_45_54_pcnt",
    "marriage_age_median_male", "marriage_age_median_female",
    "jews_born_israel_pcnt", "jews_born_abroad_pcnt", "aliya_2002_plus_pcnt",
    "aliya_2010_plus_pcnt", "origin_israel_pcnt", "origin_asia_pcnt",
    "origin_africa_pcnt", "origin_europe_pcnt", "origin_america_pcnt",
    "difficulty_age5plus_pcnt", "difficulty_age65plus_pcnt", "employed_pcnt",
    "self_employed_pcnt", "work_hours_week_avg", "worked_age15_17_pcnt",
    "employees_top_decile_pcnt", "self_empl_median_wage",
    "self_empl_top_decile_pcnt", "households_young_18_24_pcnt",
    "households_2plus_cars_pcnt", "census_pop_total_2022",
    "census_households_2022", "pop_2017", "pop_2023",
    "pop_2023_israelis", "pop_2023_jews_and_others", "pop_2023_arabs",
    "pop_2023_foreigners", "pop_change_2017_2023_pcnt",
    # voting (tools/build_voting.py, derived flat fields)
    "turnout_2022_pcnt", "turnout_2013_pcnt", "turnout_change_2013_2022_pp",
    "eligible_voters_2022", "largest_party_2022_share_pcnt",
    # economy (tools/build_economy.py, derived flat fields)
    "spend_per_resident_2025_ils", "spend_per_resident_2024_ils",
    "own_revenue_share_pcnt", "education_share_pcnt", "welfare_share_pcnt",
    "accumulated_deficit_pcnt", "loan_burden_pcnt",
    "arnona_avg_2023_ils_m2", "arnona_avg_2025_ils_m2",
    "arnona_tariff_median_ils_m2", "arnona_tariff_year", "arnona_collection_pcnt",
    "construction_starts_2022", "construction_starts_2025",
    # infra/env (tools/build_infra_env.py, derived flat fields)
    "nearest_rail_km", "bus_stops", "bus_routes_count", "ben_gurion_km",
    "parks_near_10km", "nearest_airport_km", "nearest_port_km",
    "nearest_junction_km", "nearest_park_km", "nearest_beach_km",
    "road_accidents_5y_count", "road_dead_5y_count",
    "road_severely_injured_5y_count", "road_injured_5y_count",
    "road_pedestrians_injured_5y_count", "crime_files_2025_count", "crime_files_per_1000",
    # place services (tools/build_place_services.py, derived flat fields)
    # wave 2: CBS indices/population (tools/build_cbs_indices.py)
    "socio2023_value", "socio2023_cluster", "socio2023_decile",
    "socio2023_rank", "socio2023_rank_of",
    "periph2020_value", "periph2020_cluster", "periph2020_rank",
    "periph2020_rank_of", "periph2020_distance_tlv_km",
    "pop_2023_final", "pop_2024", "pop_2025",
    "pop_growth_2023_2024_pcnt", "pop_growth_2024_2025_pcnt",
    # wave 2: early voting derived (tools/build_voting_early.py)
    "turnout_2003_pcnt", "turnout_2009_pcnt",
    "largest_party_2003_share_pcnt",
    # wave 2: light rail (tools/build_lightrail.py)
    "nearest_lightrail_km",
    # wave 2: education / Dira / air stations derived
    # (tools/build_education_dira_air.py)
    "education_institutions_total", "education_kindergartens",
    "education_elementary", "education_middle", "education_high",
    "education_special", "education_per_1000",
    "dira_lotteries_total", "dira_units_total", "dira_subscribers_per_unit",
    "dira_median_price_m2_ils",
    "nearest_air_station_km", "air_stations_within_10km",
    # wave 2: XPLAN planning derived (tools/build_planning.py)
    "plans_total", "plans_approved", "plans_in_process",
    "plan_housing_units_delta", "plan_authorised_units",
    "public_housing_stock_units", "public_housing_vacant_units",
    "hospitals_mapped_count", "pharmacies_mapped_count", "clinics_mapped_count",
    "trauma_centres_count", "nearest_mapped_hospital_km",
    "parking_pcnt", "computers_per_household_avg",
    # wave 3: municipal elections (card/compare only, no colour measure)
    "municipal_mayor_winner_votes", "municipal_mayor_winner_share_pcnt",
    "municipal_mayor_voters", "municipal_mayor_valid",
    "municipal_mayor_invalid", "municipal_council_voters",
    "municipal_council_valid", "municipal_council_invalid",
    "municipal_winning_list_votes", "municipal_winning_list_seats",
    "municipal_council_seats_total",
    # wave 3: new-olim flow (card/compare only; never colour/rank)
    "olim_arrivals_2015_2025", "olim_arrivals_2022_2025",
    "olim_arrivals_2025", "olim_share_israel_2015_2025_pcnt",
    "olim_origin_russia_pcnt", "olim_origin_ukraine_pcnt",
    "olim_origin_usa_pcnt", "olim_origin_france_pcnt",
    "olim_origin_belarus_pcnt", "olim_origin_ethiopia_pcnt",
    "olim_origin_uk_pcnt", "olim_origin_argentina_pcnt",
    "olim_origin_brazil_pcnt", "olim_origin_canada_pcnt",
    "olim_origin_south_africa_pcnt", "olim_origin_georgia_pcnt",
    "olim_origin_other_pcnt",
)
EXTRA_TEXT_FIELDS: tuple[str, ...] = (
    "religion_majority_he", "religiosity_mode_he", "municipal_status_he",
    "top_parties_2022_text", "largest_party_2022_text", "turnout_trend_text",
    "authority_relation_text", "authority_name_he",
    "nearest_rail_name", "nearest_airport_name", "nearest_port_name",
    "nearest_junction_name", "nearest_park_name", "nearest_beach_name",
    "bus_routes_sample_text", "nearest_mapped_hospital_name",
    # wave 2 text fields
    "socio2023_basis", "top_parties_2003_text", "largest_party_2003_text",
    "nearest_lightrail_name_he", "nearest_lightrail_line_en",
    "nearest_lightrail_status", "nearest_air_station_name_he",
    "plan_latest_update_text",
    # wave 3 text fields
    "municipal_authority_name_he", "municipal_authority_type_he",
    "municipal_authority_code", "municipal_election_date",
    "municipal_scope_text", "municipal_mayor_winner_he",
    "municipal_mayor_how_text", "municipal_winning_list_he",
    "municipal_winning_list_letters", "municipal_top_lists_text",
    "municipal_source_text", "municipal_note_text", "olim_note_text",
)


_extra_cache: dict | None = None

# Weekly-refreshed files may be served from a runtime overlay outside git
# (ops/refresh_mapping.sh publishes there); the shipped file is the
# fallback/baseline. Env-overridable for tests and the PC install.
OVERLAY_STEMS = ("planning", "education_dira_air")
OLIM_ORIGINS = ("russia", "ukraine", "usa", "france", "belarus",
                "ethiopia", "uk", "argentina", "brazil", "canada",
                "south_africa", "georgia")


def runtime_overlay_dir() -> Path:
    env = os.environ.get("MAPPING_ALIYAH_RUNTIME_EXTRA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / "run-data" / "mapping-aliyah" / "extra"


def _overlay_ok(stem: str, data) -> bool:
    """Shape guard: a bad overlay must never blank the shipped data."""
    if not isinstance(data, dict):
        return False
    meta, towns = data.get("meta"), data.get("towns")
    if not isinstance(meta, dict) or not isinstance(towns, dict):
        return False
    if stem == "planning":
        coverage = meta.get("coverage")
        rich = sum(1 for t in towns.values() if isinstance(t, dict)
                   and isinstance(t.get("plans_total"), (int, float)))
        return (len(towns) >= 500 and rich >= 500
                and isinstance(coverage, dict)
                and isinstance(coverage.get("plans_total"), int)
                and coverage["plans_total"] > 0)
    if stem == "education_dira_air":
        sources = meta.get("sources")
        ids = {src.get("id") for src in sources if isinstance(src, dict)} \
            if isinstance(sources, list) else set()
        rich = sum(1 for t in towns.values()
                   if isinstance(t, dict) and t)
        return (len(towns) >= 1000 and rich >= 1000
                and {"mosdot_edu", "dira_lotteries", "air_stations"} <= ids
                and isinstance(meta.get("stats"), dict)
                and isinstance(meta["stats"].get("dira_lotteries_joined"),
                               (int, float)))
    return False


def _meta_pull_date(stem: str, data) -> str | None:
    """Pull/build date stamped in a theme file's meta, if parseable."""
    meta = (data or {}).get("meta") or {}
    raw = meta.get("generated") or meta.get("built")
    if not raw and isinstance(meta.get("sources"), list):
        raw = max((str(src.get("pull_date") or "")
                   for src in meta["sources"] if isinstance(src, dict)),
                  default="")
    try:
        return date.fromisoformat(str(raw)[:10]).isoformat()
    except (TypeError, ValueError):
        return None


def _refresh_last_success(overlay_dir: Path | None) -> str | None:
    """Last successful weekly-refresh check (status.json beside the
    overlay dir). An unchanged week publishes nothing, so the served
    file's pull date ages even though the refresh ran fine; the
    catalogue overdue flag must key off the check, not only the pull."""
    if overlay_dir is None:
        return None
    try:
        status = json.loads(
            (overlay_dir.parent / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = status.get("last_success") if isinstance(status, dict) else None
    try:
        return date.fromisoformat(str(raw)[:10]).isoformat()
    except (TypeError, ValueError):
        return None


def load_extra(extra_dir: Path = EXTRA_DIR, overlay_dir=None) -> dict:
    """Merge every data/extra/*.json theme file. Missing/bad files are
    skipped: the map must still work with founding-era facts only.
    Cached: the sidebar asks for point layers on every rerun.
    overlay_dir: None = runtime overlay for the default dir only;
    pass a Path to force one (tests), or False to disable."""
    global _extra_cache
    if extra_dir == EXTRA_DIR and overlay_dir is None and _extra_cache is not None:
        return _extra_cache
    if overlay_dir is None:
        overlay_dir = runtime_overlay_dir() if extra_dir == EXTRA_DIR else False
    merged = _load_extra(extra_dir, overlay_dir or None)
    if extra_dir == EXTRA_DIR and overlay_dir == runtime_overlay_dir():
        _extra_cache = merged
    return merged


def _load_extra(extra_dir: Path, overlay_dir: Path | None = None) -> dict:
    merged: dict = {"meta": {}, "towns": {}, "points": {}, "national": {}}
    try:
        files = sorted(extra_dir.glob("*.json"))
    except OSError:
        return merged
    last_success = _refresh_last_success(overlay_dir)
    for path in files:
        try:
            shipped = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            shipped = None
        data, served_from = shipped, "shipped"
        if overlay_dir is not None and path.stem in OVERLAY_STEMS:
            try:
                candidate = json.loads(
                    (overlay_dir / path.name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                candidate = None
            # Overlay wins only when shape-valid AND not older than the
            # shipped file: a later deploy with fresher shipped data
            # must not be masked by a stale overlay.
            cand_date = _meta_pull_date(path.stem, candidate)
            ship_date = _meta_pull_date(path.stem, shipped)
            if (_overlay_ok(path.stem, candidate) and cand_date
                    and (not ship_date or cand_date >= ship_date)):
                data, served_from = candidate, "runtime overlay"
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("meta"), dict):
            meta = dict(data["meta"])
            if path.stem in OVERLAY_STEMS:
                meta["_served_from"] = served_from
                if last_success:
                    meta["_refresh_last_success"] = last_success
            merged["meta"][path.stem] = meta
        # municipal.json is keyed by authority, not town: expand via
        # town_codes, keeping the full record for card derivation only
        # (flat fields are what reach feature properties).
        authorities = data.get("authorities")
        if isinstance(authorities, dict):
            for authority in authorities.values():
                if not isinstance(authority, dict):
                    continue
                for code in authority.get("town_codes") or []:
                    merged["towns"].setdefault(str(code), {})[
                        "municipal_authority"] = authority
        towns = data.get("towns")
        if isinstance(towns, dict):
            for code, fields in towns.items():
                if isinstance(fields, dict):
                    target = merged["towns"].setdefault(str(code), {})
                    # voting.json (2013-2022) + voting_early.json (2003/2009)
                    # both carry a nested knesset dict: merge by year, never
                    # let one file wipe the other's elections.
                    knesset = fields.get("knesset")
                    if isinstance(knesset, dict) and isinstance(
                        target.get("knesset"), dict
                    ):
                        fields = {**fields, "knesset": {
                            **target["knesset"], **knesset}}
                    target.update(fields)
        points = data.get("points")
        if isinstance(points, dict):
            for layer, rows in points.items():
                if isinstance(rows, list):
                    merged["points"].setdefault(layer, []).extend(
                        r for r in rows if isinstance(r, dict)
                    )
        national = data.get("national")
        if isinstance(national, dict):
            merged["national"].update(national)
            if path.stem == "olim":
                merged["national"].update(_olim_national_flat(national))
    return merged


def _olim_national_flat(national: dict) -> dict:
    """Flat Israel-column values for the olim card rows."""
    by_year = national.get("arrivals_by_year") or {}
    total = sum(v for v in by_year.values() if isinstance(v, (int, float)))
    if not total:
        return {}
    out = {
        "olim_arrivals_2015_2025": total,
        "olim_arrivals_2022_2025": sum(
            by_year.get(str(y), 0) for y in range(2022, 2026)),
        "olim_arrivals_2025": by_year.get("2025"),
        "olim_share_israel_2015_2025_pcnt": 100.0,
    }
    origins = national.get("origin_country_2015_2025") or {}
    named = 0
    for name in OLIM_ORIGINS:
        if isinstance(origins.get(name), (int, float)):
            out[f"olim_origin_{name}_pcnt"] = round(
                100 * origins[name] / total, 1)
            named += origins[name]
    out["olim_origin_other_pcnt"] = round(100 * (total - named) / total, 1)
    return out


def _derive_municipal(authority) -> dict:
    """Flat card fields from one municipal authority record.

    Authority-wide always: a regional-council village shows its council's
    result labelled as such, never as the village's own. Regional heads
    are name-only (the gazette publishes no vote counts for them)."""
    if not isinstance(authority, dict) or not authority:
        return {}
    out = {
        "municipal_authority_name_he": authority.get("name_he"),
        "municipal_authority_type_he": authority.get("type_he"),
        "municipal_authority_code": str(authority.get("authority_code") or ""),
        "municipal_election_date": (
            f"{authority.get('election_date')} (from gazette issue range; "
            "notice date unparsed)"
            if authority.get("election_date_source")
            else authority.get("election_date")),
    }
    regional = authority.get("type_he") == "מועצה אזורית"
    out["municipal_scope_text"] = (
        f"{authority.get('name_he')} regional council — authority-wide "
        "result, not this village's own"
        if regional else
        f"{authority.get('name_he')} ({authority.get('type_he')}) — "
        "authority-wide result")
    issues = authority.get("gazette_issues") or []
    if issues:
        out["municipal_source_text"] = (
            "Reshumot, Yalkut ha-Pirsumim issue "
            + ", ".join(str(i) for i in issues)
            + " (Ministry of Interior election manager)")
    notes = []
    if authority.get("validation_flags"):
        notes.append(
            "Official notice totals are internally inconsistent for this "
            "authority; figures are shown as printed in the gazette.")
    if authority.get("correction_notices_unapplied"):
        notes.append(
            "A court-ordered correction notice (Yalkut ha-Pirsumim issue "
            + ", ".join(str(i) for i in
                        authority["correction_notices_unapplied"])
            + ") changed council seats after this result and is not "
            "applied in the seat figures above.")
    if not authority.get("regional_head"):
        if not authority.get("mayor"):
            notes.append("No mayor result found in the notices searched; "
                         "council result only.")
        if not authority.get("council"):
            notes.append("No council result found in the notices searched; "
                         "mayor result only.")
    if notes:
        out["municipal_note_text"] = " ".join(notes)
    mayor = authority.get("mayor") or {}
    regional_head = authority.get("regional_head") or {}
    derived = authority.get("derived") or {}
    if regional_head.get("winner_he"):
        out["municipal_mayor_winner_he"] = regional_head["winner_he"]
        out["municipal_mayor_how_text"] = (
            "Regional council head, declared unopposed; the gazette "
            "publishes no vote counts for regional councils"
            if regional_head.get("unopposed") else
            "Regional council head; the gazette publishes the name only, "
            "no vote counts")
    elif mayor.get("winner_he") or derived.get("mayor_winner_he"):
        out["municipal_mayor_winner_he"] = (
            derived.get("mayor_winner_he") or mayor.get("winner_he"))
        rounds = mayor.get("rounds") or []
        final = rounds[-1] if rounds else {}
        if derived.get("mayor_winner_votes") is not None:
            out["municipal_mayor_winner_votes"] = derived["mayor_winner_votes"]
        if derived.get("mayor_winner_share_pcnt") is not None:
            out["municipal_mayor_winner_share_pcnt"] = (
                derived["mayor_winner_share_pcnt"])
        for src, dst in (("voters", "municipal_mayor_voters"),
                         ("valid", "municipal_mayor_valid"),
                         ("invalid", "municipal_mayor_invalid")):
            if final.get(src) is not None:
                out[dst] = final[src]
        repeat = authority.get("mayor_repeat") or {}
        if repeat:
            out["municipal_mayor_how_text"] = (
                "2024-cycle result shown; a repeat mayoral election was "
                f"held {repeat.get('date') or 'later'} (see catalogue notes)")
        elif final.get("repeat_election"):
            out["municipal_mayor_how_text"] = (
                f"Decided in a repeat runoff, {final.get('date')}")
        elif len(rounds) > 1:
            out["municipal_mayor_how_text"] = (
                f"Decided in a runoff, {final.get('date')}")
        elif mayor.get("unopposed") and rounds:
            against = final.get("against_votes")
            out["municipal_mayor_how_text"] = (
                "Single candidate on a for/against ballot"
                + (f" ({against:,} against)" if against is not None else ""))
        elif mayor.get("unopposed"):
            out["municipal_mayor_how_text"] = (
                "Declared unopposed; no ballot figures published")
        elif rounds:
            out["municipal_mayor_how_text"] = "Decided in the first round"
    council = authority.get("council") or {}
    lists = [row for row in council.get("lists") or [] if isinstance(row, dict)]
    if lists:
        ranked = sorted(
            lists,
            key=lambda r: (-(r.get("seats") or 0), -(r.get("votes") or 0)))
        winning = ranked[0]
        out["municipal_winning_list_he"] = (
            derived.get("winning_list_he") or winning.get("name_he"))
        out["municipal_winning_list_letters"] = (
            derived.get("winning_list_letters") or winning.get("letters"))
        votes = derived.get("winning_list_votes", winning.get("votes"))
        if votes is not None:
            out["municipal_winning_list_votes"] = votes
        seats = derived.get("winning_list_seats", winning.get("seats"))
        if seats is not None:
            out["municipal_winning_list_seats"] = seats
        if council.get("seats_total") is not None:
            out["municipal_council_seats_total"] = council["seats_total"]
        for src, dst in (("voters", "municipal_council_voters"),
                         ("valid", "municipal_council_valid"),
                         ("invalid", "municipal_council_invalid")):
            if council.get(src) is not None:
                out[dst] = council[src]
        top = []
        for row in ranked[:4]:
            label = row.get("name_he") or row.get("letters") or "?"
            bits = []
            if row.get("votes") is not None:
                bits.append(f"{row['votes']:,} votes")
            if row.get("seats") is not None:
                bits.append(f"{row['seats']} seats")
            top.append(label + (f" ({', '.join(bits)})" if bits else ""))
        if council.get("single_list_declared"):
            top = [f"{top[0]} — single list declared, no ballot figures"
                   ] if top else top
        if top:
            out["municipal_top_lists_text"] = " · ".join(top)
    return {k: v for k, v in out.items() if v is not None and v != ""}


def _derive_olim(town: dict) -> dict:
    """Flat card fields from the olim flow record. Absence stays blank:
    a town with no record had <5 matched arrivals or an unmatched name,
    never zero. The Ministry 2014-2023 block is deliberately not a card
    row (overlapping period, different vintage)."""
    total = town.get("arrivals_2015_2025")
    if not isinstance(total, (int, float)):
        return {}
    out = {"olim_arrivals_2015_2025": total}
    if town.get("arrivals_2022_2025") is not None:
        out["olim_arrivals_2022_2025"] = town["arrivals_2022_2025"]
    by_year = town.get("by_year") or {}
    if by_year.get("2025") is not None:
        out["olim_arrivals_2025"] = by_year["2025"]
    # Share of Israel needs the national total; attached in _attach_extra
    # via the national block (see olim_share_israel_2015_2025_pcnt there).
    suppressed = []
    if town.get("arrivals_2022_2025") is None:
        suppressed.append("2022–2025 total")
    if by_year.get("2025") is None:
        suppressed.append("2025 figure")
    if suppressed:
        out["olim_note_text"] = (
            "Blank " + " and ".join(suppressed) + ": suppressed because "
            "the cell is under 5 (or complementary suppression) — "
            "blank, not zero.")
    origins = town.get("origin_country_2015_2025") or {}
    if total:
        for name in (*OLIM_ORIGINS, "other"):
            if isinstance(origins.get(name), (int, float)):
                out[f"olim_origin_{name}_pcnt"] = round(
                    100 * origins[name] / total, 1)
    return out


def _derive_extra(town: dict, parties: dict) -> dict:
    """Flat measure/card fields derived from nested theme records
    (voting history, municipal finances). Derived, labelled as such in
    the catalogue; source values are never altered."""
    out = {}
    knesset = town.get("knesset") or {}
    if isinstance(knesset, dict) and knesset:
        years = sorted(knesset)
        latest = knesset.get("2022") or {}
        first = knesset.get("2013") or {}
        if latest.get("turnout_pcnt") is not None:
            out["turnout_2022_pcnt"] = latest["turnout_pcnt"]
        if first.get("turnout_pcnt") is not None:
            out["turnout_2013_pcnt"] = first["turnout_pcnt"]
        if out.get("turnout_2022_pcnt") is not None and out.get("turnout_2013_pcnt") is not None:
            out["turnout_change_2013_2022_pp"] = round(
                out["turnout_2022_pcnt"] - out["turnout_2013_pcnt"], 1
            )
        if latest.get("eligible") is not None:
            out["eligible_voters_2022"] = latest["eligible"]
        top = latest.get("top") or []
        names = (parties or {}).get("2022") or {}
        labelled = []
        for entry in top[:4]:
            name = (names.get(entry.get("letters")) or {}).get("party_en") or entry.get("letters")
            labelled.append(f"{name} {entry.get('share_pcnt')}%")
        if labelled:
            out["top_parties_2022_text"] = " · ".join(labelled)
            out["largest_party_2022_text"] = labelled[0].rsplit(" ", 1)[0]
            out["largest_party_2022_share_pcnt"] = top[0].get("share_pcnt")
        for year in ("2003", "2009"):
            row = knesset.get(year) or {}
            if row.get("turnout_pcnt") is not None:
                out[f"turnout_{year}_pcnt"] = row["turnout_pcnt"]
        early_top = (knesset.get("2003") or {}).get("top") or []
        early_names = (parties or {}).get("2003") or {}
        early_labelled = []
        for entry in early_top[:4]:
            name = (early_names.get(entry.get("letters")) or {}).get(
                "party_en") or entry.get("letters")
            early_labelled.append(f"{name} {entry.get('share_pcnt')}%")
        if early_labelled:
            out["top_parties_2003_text"] = " · ".join(early_labelled)
            out["largest_party_2003_text"] = early_labelled[0].rsplit(" ", 1)[0]
            out["largest_party_2003_share_pcnt"] = early_top[0].get("share_pcnt")
        trend = [
            f"{y} {knesset[y]['turnout_pcnt']}%"
            for y in years
            if isinstance(knesset[y], dict) and knesset[y].get("turnout_pcnt") is not None
        ]
        if trend:
            out["turnout_trend_text"] = " → ".join(trend)
    muni = town.get("municipal_2025") or {}
    if isinstance(muni, dict):
        for src, dst in (
            ("spend_per_resident_ils", "spend_per_resident_2025_ils"),
            ("spend_per_resident_ils_2024", "spend_per_resident_2024_ils"),
            ("own_revenue_share_pct", "own_revenue_share_pcnt"),
            ("education_share_of_spend_pct", "education_share_pcnt"),
            ("welfare_share_of_spend_pct", "welfare_share_pcnt"),
            ("arnona_collected_share_of_revenue_pct", "arnona_share_revenue_pcnt"),
            ("accumulated_deficit_pct_of_revenue", "accumulated_deficit_pcnt"),
            ("loan_burden_pct_of_revenue", "loan_burden_pcnt"),
        ):
            if muni.get(src) is not None:
                out[dst] = muni[src]
    arnona = town.get("arnona") or {}
    if isinstance(arnona, dict):
        avg = arnona.get("avg_residential_ils_m2_year") or {}
        for year in ("2023", "2024", "2025"):
            if avg.get(year) is not None:
                out[f"arnona_avg_{year}_ils_m2"] = avg[year]
        tariff = arnona.get("tariff_residential_ils_m2_year") or {}
        if tariff.get("median") is not None:
            out["arnona_tariff_median_ils_m2"] = tariff["median"]
        if arnona.get("tariff_year") is not None:
            out["arnona_tariff_year"] = arnona["tariff_year"]
        if arnona.get("collection_current_pct") is not None:
            out["arnona_collection_pcnt"] = arnona["collection_current_pct"]
    construction = (town.get("construction") or {}).get("starts_by_year") or {}
    for year in ("2022", "2025"):
        if construction.get(year) is not None:
            out[f"construction_starts_{year}"] = construction[year]
    for src, dst in (
        ("nearest_rail_km", "nearest_rail_km"),
        # Bus 0 means "none found in outline/1.5km in MOT GTFS", mostly
        # places outside that feed: shown as no data, never as "no buses".
        ("bus_stops", "bus_stops"),
        ("bus_routes_count", "bus_routes_count"),
        ("ben_gurion_km", "ben_gurion_km"),
        ("parks_near_10km", "parks_near_10km"),
    ):
        if town.get(src) is not None and not (
            dst in ("bus_stops", "bus_routes_count") and town[src] == 0
        ):
            out[dst] = town[src]
    for nested, name_dst, km_dst in (
        ("nearest_rail", "nearest_rail_name", None),
        ("nearest_airport", "nearest_airport_name", "nearest_airport_km"),
        ("nearest_port", "nearest_port_name", "nearest_port_km"),
        ("nearest_motorway_junction", "nearest_junction_name", "nearest_junction_km"),
        ("nearest_park_or_reserve", "nearest_park_name", "nearest_park_km"),
        ("nearest_beach", "nearest_beach_name", "nearest_beach_km"),
    ):
        row = town.get(nested) or {}
        if isinstance(row, dict):
            if row.get("name"):
                out[name_dst] = row["name"]
            if km_dst and row.get("km") is not None:
                out[km_dst] = row["km"]
    if town.get("bus_routes_sample"):
        out["bus_routes_sample_text"] = ", ".join(str(x) for x in town["bus_routes_sample"])
    accidents = town.get("road_accidents_5y") or {}
    if isinstance(accidents, dict):
        for src, dst in (
            ("accidents", "road_accidents_5y_count"),
            ("dead", "road_dead_5y_count"),
            ("severely_injured", "road_severely_injured_5y_count"),
            ("injured_total", "road_injured_5y_count"),
            ("pedestrians_injured", "road_pedestrians_injured_5y_count"),
            ("accidents_per_km2", "road_accidents_per_km2"),
        ):
            if accidents.get(src) is not None:
                out[dst] = accidents[src]
    crime = town.get("crime_files_2025") or {}
    if isinstance(crime, dict):
        if crime.get("investigation_files") is not None:
            out["crime_files_2025_count"] = crime["investigation_files"]
        if crime.get("per_1000_residents") is not None:
            out["crime_files_per_1000"] = crime["per_1000_residents"]
    housing = town.get("public_housing") or {}
    if isinstance(housing, dict):
        if housing.get("stock_units") is not None:
            out["public_housing_stock_units"] = housing["stock_units"]
        if housing.get("vacant_units") is not None:
            out["public_housing_vacant_units"] = housing["vacant_units"]
    health = town.get("health") or {}
    if isinstance(health, dict):
        for src, dst in (
            ("hospitals_osm_mapped", "hospitals_mapped_count"),
            ("pharmacies_osm_mapped", "pharmacies_mapped_count"),
            ("clinics_doctors_osm_mapped", "clinics_mapped_count"),
            ("trauma_treatment_centres_moh", "trauma_centres_count"),
        ):
            if health.get(src) is not None:
                out[dst] = health[src]
        nearest_h = health.get("nearest_mapped_hospital_osm") or {}
        if isinstance(nearest_h, dict):
            if nearest_h.get("name"):
                out["nearest_mapped_hospital_name"] = nearest_h["name"]
            if nearest_h.get("straight_line_km_from_town_centroid") is not None:
                out["nearest_mapped_hospital_km"] = nearest_h[
                    "straight_line_km_from_town_centroid"
                ]
    for f in ("parking_pcnt", "computers_per_household_avg"):
        if town.get(f) is not None:
            out[f] = town[f]
    education = town.get("education") or {}
    if isinstance(education, dict) and education:
        if education.get("institutions_total") is not None:
            out["education_institutions_total"] = education["institutions_total"]
        serving = education.get("serving_level") or {}
        for src, dst in (("kindergarten", "education_kindergartens"),
                         ("elementary", "education_elementary"),
                         ("middle", "education_middle"),
                         ("high", "education_high")):
            if serving.get(src) is not None:
                out[dst] = serving[src]
        if education.get("special_education_institutions") is not None:
            out["education_special"] = education[
                "special_education_institutions"]
        if education.get("institutions_per_1000_residents") is not None:
            out["education_per_1000"] = education[
                "institutions_per_1000_residents"]
    dira = town.get("dira_behanacha") or {}
    if isinstance(dira, dict) and dira:
        for src, dst in (("lotteries_total", "dira_lotteries_total"),
                         ("housing_units_total", "dira_units_total"),
                         ("subscribers_per_unit", "dira_subscribers_per_unit"),
                         ("median_price_per_m2_nis", "dira_median_price_m2_ils")):
            if dira.get(src) is not None:
                out[dst] = dira[src]
    air = town.get("air_quality") or {}
    if isinstance(air, dict) and air:
        if air.get("nearest_station_distance_km") is not None:
            out["nearest_air_station_km"] = air["nearest_station_distance_km"]
        if air.get("stations_within_10km") is not None:
            out["air_stations_within_10km"] = air["stations_within_10km"]
        if air.get("nearest_station_name_he"):
            out["nearest_air_station_name_he"] = air["nearest_station_name_he"]
    # plans_total 0 means jurisdiction-fallback only (no locality-name
    # match): omit, so it reads no-data, never "no plans".
    if town.get("plans_total"):
        out["plans_total"] = town["plans_total"]
        groups = town.get("status_groups") or {}
        if groups.get("approved") is not None:
            out["plans_approved"] = groups["approved"]
        if groups.get("in_process") is not None:
            out["plans_in_process"] = groups["in_process"]
        if town.get("housing_units_delta_total") is not None:
            out["plan_housing_units_delta"] = town["housing_units_delta_total"]
        if town.get("authorised_units_total") is not None:
            out["plan_authorised_units"] = town["authorised_units_total"]
        if town.get("latest_update"):
            out["plan_latest_update_text"] = str(town["latest_update"])
    out.update(_derive_municipal(town.get("municipal_authority")))
    out.update(_derive_olim(town))
    if town.get("authority_relation"):
        out["authority_relation_text"] = (
            "own local authority"
            if town["authority_relation"] == "own_authority"
            else "regional council figures"
        )
    authority = town.get("authority") or {}
    if isinstance(authority, dict) and authority.get("name_he"):
        out["authority_name_he"] = authority["name_he"]
    return out


def _attach_extra(collection: dict, extra: dict) -> dict:
    """Merge extra theme fields into feature properties by cbs-<code> key."""
    towns = extra.get("towns") or {}
    meta = extra.get("meta") or {}
    parties = {
        **((meta.get("voting_early") or {}).get("parties") or {}),
        **((meta.get("voting") or {}).get("parties") or {}),
    }
    national_total = (extra.get("national") or {}).get(
        "olim_arrivals_2015_2025")
    for feature in collection["features"]:
        props = feature["properties"]
        key = str(props.get("key") or "")
        town = towns.get(key[4:]) if key.startswith("cbs-") else towns.get(key)
        if town:
            merged_town = {**town, **_derive_extra(town, parties)}
            if (merged_town.get("olim_arrivals_2015_2025") is not None
                    and national_total):
                merged_town["olim_share_israel_2015_2025_pcnt"] = round(
                    100 * merged_town["olim_arrivals_2015_2025"]
                    / national_total, 2)
            for name in (*EXTRA_FIELDS, *EXTRA_TEXT_FIELDS):
                if merged_town.get(name) is not None and name not in props:
                    props[name] = merged_town[name]
        if key.startswith("cbs-"):
            # Honest blanks: missing authority / suppressed olim flow
            # must read as "not published", never as zero or no election.
            if not props.get("municipal_authority_code"):
                props.setdefault(
                    "municipal_note_text",
                    "No 2024-cycle local-election result found for this "
                    "place's authority in the Reshumot notices searched "
                    "(38 authorities missing, incl. Judea/Samaria under a "
                    "separate publication). Blank is not zero votes.")
            if props.get("olim_arrivals_2015_2025") is None:
                props.setdefault(
                    "olim_note_text",
                    "Blank means fewer than 5 matched new-olim arrivals "
                    "recorded here 2015–2025, or the absorption-locality "
                    "name did not match a CBS code — never zero.")
    return collection


def _pulled_overdue(pulled, today: date | None = None,
                    last_success=None) -> bool:
    """Overdue only if neither a fresh pull nor a successful weekly
    refresh check (which may legitimately find no change) is recent."""
    dates = []
    for raw in (pulled, last_success):
        try:
            dates.append(date.fromisoformat(str(raw)[:10]))
        except (TypeError, ValueError):
            pass
    if not dates:
        return False
    today = today or datetime.now(ZoneInfo("Asia/Jerusalem")).date()
    return (today - max(dates)).days > 14


_OVERDUE = " — REFRESH OVERDUE (>14 days since pull; weekly refresh may have failed)"


def attribution_line(built_date: str) -> str:
    """One-line source attribution with links, shown beside the built date.

    Vintages themselves live in the data catalogue (each figure also
    carries its own); this line names and links the sources the page
    already credits in words, so attribution is reachable, not buried.
    The retrieval date is the caller's runtime build date, never a
    hardcoded value that would rot.
    """
    return (
        "Sources: [CBS via data.gov.il](https://data.gov.il) (localities file "
        "and Census 2022), [Wikidata](https://www.wikidata.org) \"founded by\" "
        "and founding years marked Wikidata (CC0), and "
        "[\u00a9 OpenStreetMap contributors](https://www.openstreetmap.org/copyright) "
        "(ODbL) for outlines and point layers. OpenStreetMap and Wikidata were "
        f"retrieved at build on {built_date}. Each dataset's vintage or pull "
        "date is in the data catalogue below; where no date is held it says "
        "\"vintage not recorded\"."
    )


def load_catalogue(path: Path = CATALOGUE, extra: dict | None = None,
                   today: date | None = None) -> list[dict]:
    """Every dataset considered, live or not: the honest 'everything' view.

    Vintage/coverage for the weekly-refreshed datasets (XPLAN planning,
    education, Dira, air stations) are rendered from the loaded extra
    meta — shipped or runtime overlay — so a refresh can never leave a
    stale static label behind; a pull older than 14 days is flagged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("datasets") if isinstance(data, dict) else data
    rows = [dict(r) for r in rows if isinstance(r, dict)] \
        if isinstance(rows, list) else []
    if extra is None:
        extra = load_extra() if path == CATALOGUE else {}
    meta = (extra or {}).get("meta") or {}
    planning = meta.get("planning") or {}
    edu_sources = {
        s.get("id"): s
        for s in (meta.get("education_dira_air") or {}).get("sources") or []
        if isinstance(s, dict)}
    try:
        _built = built_at().strftime("%-d %B %Y")
    except OSError:
        _built = ""
    for row in rows:
        name = str(row.get("name") or "")
        if name.startswith("iplan XPLAN") and planning:
            coverage = planning.get("coverage") or {}
            pulled = planning.get("generated")
            row["vintage"] = (
                "Plans updated daily in source (max last_update "
                f"{coverage.get('latest_plan_update_in_source')}); "
                f"pulled {pulled}"
                + (_OVERDUE if _pulled_overdue(
                    pulled, today, planning.get("_refresh_last_success"))
                   else ""))
            if coverage.get("plans_total"):
                row["coverage"] = (
                    f"{coverage['plans_total']:,} plans; "
                    f"{coverage.get('plans_matched_to_town', 0):,} matched "
                    f"to {coverage.get('towns_with_plans', 0):,} towns by "
                    "Hebrew locality name (exact/normalised/reviewed "
                    "aliases); plans with no locality name excluded from "
                    "town totals")
        source_id = ("mosdot_edu" if name.startswith("Education institutions")
                     else "dira_lotteries" if name.startswith("Dira BeHanacha")
                     else "air_stations" if name.startswith("Air-quality")
                     else None)
        source = edu_sources.get(source_id) if source_id else None
        if source:
            pulled = source.get("pull_date")
            edu_last_success = (meta.get("education_dira_air") or {}).get(
                "_refresh_last_success")
            modified = source.get("dataset_modified")
            if source_id == "air_stations":
                row["vintage"] = (
                    f"Station list modified {modified}; pulled {pulled}"
                    + (_OVERDUE if _pulled_overdue(
                        pulled, today, edu_last_success) else ""))
            elif source_id == "dira_lotteries":
                row["vintage"] = (
                    f"Resource modified {modified}, weekly refresh; "
                    f"pulled {pulled}"
                    + (_OVERDUE if _pulled_overdue(
                        pulled, today, edu_last_success) else ""))
            else:
                row["vintage"] = (
                    f"Resource modified {modified}; pulled {pulled}"
                    + (_OVERDUE if _pulled_overdue(
                        pulled, today, edu_last_success) else ""))
            if source.get("coverage"):
                row["coverage"] = source["coverage"]
        # Honest vintage wording: a vague "build date" becomes the actual
        # retrieval date held at runtime, and a missing vintage says so
        # instead of a dash a reader could mistake for zero or current.
        vintage = str(row.get("vintage") or "").strip()
        if vintage in ("", "\u2014", "-"):
            row["vintage"] = "vintage not recorded"
        elif vintage.lower().startswith("build date"):
            row["vintage"] = (
                f"retrieved at build, {_built}" if _built
                else "retrieved at build; build date not recorded"
            )
    return rows


def load(path: Path = DATA) -> dict:
    """The localities layer, from the built file.

    Core towns are shadow-compared only (ZIONDATA_TOWNS_SOURCE=shadow|core):
    the 1,708 localities carry founding years, population and outlines core
    does not have, and no osm_id join key, so the file is always what is
    served here. See shared/towns.py. Rich CBS town facts are then joined
    from cbs_town_info.json by locality code.
    """
    collection = _read(path)
    if towns is not None and path == DATA:
        towns.mapping_shadow(collection)  # logs the diff; never raises, never serves
    collection = _attach_town_info(collection, load_town_info())
    if path == DATA:
        collection = _attach_extra(collection, load_extra())
    return collection


def frame(collection: dict) -> pd.DataFrame:
    """One row per locality: the feature properties, in feature order."""
    df = pd.DataFrame([f["properties"] for f in collection["features"]])
    df["founded"] = df["founded"].astype("Int64")
    df["population"] = df["population"].astype("Int64")
    df["socio_cluster"] = df["socio_cluster"].astype("Int64")
    for col in MEASURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.NA
    for col in ("district", "subdistrict", *SHOWN_CENSUS_FIELDS):
        if col not in df.columns:
            df[col] = None
    for col in EXTRA_FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.NA
    for col in EXTRA_TEXT_FIELDS:
        if col not in df.columns:
            df[col] = None
    return df.copy()  # de-fragment after adding the extra columns


def matches_name(df: pd.DataFrame, query: str) -> pd.Series:
    """Rows whose English, Hebrew or Arabic name contains the query.

    Matching is case-insensitive and literal, so a Hebrew or Arabic search is
    not read as a pattern. A blank query matches every row.
    """
    q = " ".join(str(query or "").casefold().split())
    if not q or df.empty:
        return pd.Series(True, index=df.index)
    blob = pd.Series("", index=df.index, dtype="object")
    for col in ("name", "name_he", "name_ar"):
        if col in df.columns:
            blob = blob.str.cat(df[col].fillna("").astype(str).str.casefold(), sep=" ")
    return blob.str.contains(q, regex=False)


def mask(
    df: pd.DataFrame,
    years: tuple[int, int],
    include_undated: bool,
    families: list[str] | None = None,
    regions: list[str] | None = None,
) -> pd.Series:
    """Which rows survive the filters. Years before FIRST_YEAR count as FIRST_YEAR."""
    year = df["founded"].clip(lower=FIRST_YEAR)
    dated = year.between(years[0], years[1]).fillna(False).astype(bool)
    keep = dated | (df["founded"].isna() & include_undated)
    if families is not None:
        keep &= df["family"].isin(families)
    if regions is not None:
        keep &= df["region"].isin(regions)
    return keep


# Colour-by measures beyond founding era: (label, column, format kind).
# Census 2022 unless the label says otherwise; grey always means no data.
MEASURES = {
    "era": ("Founding era", None, None),
    "socio": ("Money & work · Socioeconomic cluster (CBS 2019)", "socio_cluster", "cluster"),
    "age_median": ("People · Median age (Census 2022)", "age_median", "years"),
    "household_size": ("People · Household size (Census 2022)", "household_size_avg", "people"),
    "children": ("People · Aged 0–19 (Census 2022)", "age_0_19_pcnt", "pcnt"),
    "elderly": ("People · Aged 65+ (Census 2022)", "age_65_plus_pcnt", "pcnt"),
    "change": ("People · Population change since 2008 (Census 2022)", "change_since_2008_pcnt", "pcnt"),
    "degree": ("Money & work · Academic degree, age 15+ (Census 2022)", "academic_degree_pcnt", "pcnt"),
    "wage": ("Money & work · Median employee wage (Census 2022)", "employee_median_annual_wage", "wage"),
    "worked": ("Money & work · Worked in past year, age 15+ (Census 2022)", "worked_past_year_pcnt", "pcnt"),
    "own": ("Housing · Households who own their home (Census 2022)", "own_home_pcnt", "pcnt"),
    "rent": ("Housing · Households who rent their home (Census 2022)", "rent_home_pcnt", "pcnt"),
    "elevation": ("Place · Average elevation (CBS localities file, updated 2025)", "elevation_m", "metres"),
    "pop_growth": ("People · Population growth 2017–2023 (CBS localities files)", "pop_change_2017_2023_pcnt", "pcnt"),
    "working_age": ("People · Aged 20–64 (Census 2022)", "age_20_64_pcnt", "pcnt"),
    "dependency": ("People · Dependents per 1,000 working-age (Census 2022)", "dependency_ratio", "count"),
    "density": ("People · Population density, people/km² (CBS Census 2022 measure)", "pop_density", "count"),
    "married_young": ("People · Married at 18–34 (Census 2022)", "married_18_34_pcnt", "pcnt"),
    "difficulty65": ("People · Difficulty in daily functioning, 65+ (Census 2022)", "difficulty_age65plus_pcnt", "pcnt"),
    "top_decile": ("Money & work · Employees in top wage decile (Census 2022)", "employees_top_decile_pcnt", "pcnt"),
    "self_employed": ("Money & work · Self-employed (Census 2022)", "self_employed_pcnt", "pcnt"),
    "work_hours": ("Money & work · Average work week (Census 2022)", "work_hours_week_avg", "hours"),
    "self_empl_wage": ("Money & work · Median self-employed wage (Census 2022)", "self_empl_median_wage", "wage"),
    "cars2": ("Housing · Households with 2+ cars (Census 2022)", "households_2plus_cars_pcnt", "pcnt"),
    "turnout2022": ("Voting · Turnout at local polling stations, Knesset 2022", "turnout_2022_pcnt", "pcnt"),
    "turnout_change": ("Voting · Local-station turnout change 2013–2022 (percentage points)", "turnout_change_2013_2022_pp", "pp"),
    "largest_party_share": ("Voting · Largest party share, Knesset 2022", "largest_party_2022_share_pcnt", "pcnt"),
    "arnona_avg": ("Money & work · Average residential arnona charged, 2025 (authority/council level)", "arnona_avg_2025_ils_m2", "ils_m2"),
    "arnona_tariff": ("Money & work · Residential arnona tariff, median zone (authority/council; year varies, see card)", "arnona_tariff_median_ils_m2", "ils_m2"),
    "spend_resident": ("Money & work · Municipal spend per resident, 2025 (authority/council level)", "spend_per_resident_2025_ils", "ils"),
    "own_revenue": ("Money & work · Own-revenue share of municipal budget, 2025 (authority/council level)", "own_revenue_share_pcnt", "pcnt"),
    "arnona_collection": ("Money & work · Arnona collection rate, 2025 (authority/council level)", "arnona_collection_pcnt", "pcnt"),
    "education_share": ("Money & work · Education share of municipal spend, 2025 (authority/council level)", "education_share_pcnt", "pcnt"),
    "construction2025": ("Housing · Dwelling starts 2025 (38 largest-building towns)", "construction_starts_2025", "count"),
    "rail_km": ("Transport · Distance to nearest rail station, straight line (OSM Dec 2026)", "nearest_rail_km", "km"),
    "bus_stops": ("Transport · Bus stops in/near town (MOT GTFS Dec 2026; 0 = no data)", "bus_stops", "count"),
    "bus_routes": ("Transport · Bus route numbers calling here (MOT GTFS Dec 2026; 0 = no data)", "bus_routes_count", "count"),
    "ben_gurion_km": ("Transport · Distance to Ben Gurion Airport, straight line", "ben_gurion_km", "km"),
    "parks_near": ("Environment · Named parks/reserves within 10 km (OSM Dec 2026)", "parks_near_10km", "count"),
    "beach_km": ("Environment · Distance to nearest beach, straight line (OSM Dec 2026)", "nearest_beach_km", "km"),
    "parking": ("Housing · Households with parking (Census 2022)", "parking_pcnt", "pcnt"),
    "public_housing_vacant": ("Housing · Vacant public-housing units (2025)", "public_housing_vacant_units", "count"),
    "hospital_km": ("Health · Distance to nearest mapped hospital, straight line (OSM Dec 2026)", "nearest_mapped_hospital_km", "km"),
    "pharmacies": ("Health · Pharmacies mapped in OpenStreetMap (Dec 2026; absent = none mapped)", "pharmacies_mapped_count", "count"),
    "socio2023": ("Money & work · Socioeconomic cluster (CBS 2023, new formula)", "socio2023_cluster", "cluster"),
    "periph2020": ("Place · Peripherality index (CBS 2020; higher = more central)", "periph2020_value", "index"),
    "pop_growth_2024": ("People · Population growth 2023–2024 (CBS end-of-year)", "pop_growth_2023_2024_pcnt", "pcnt"),
    "population2025": ("People · Population end-2025 (CBS estimate, incl. foreigners)", "pop_2025", "count"),
    "pop_growth_2025": ("People · Population growth 2024–2025 (CBS end-of-year)", "pop_growth_2024_2025_pcnt", "pcnt"),
    "education_per_1000": ("Education · Institutions per 1,000 residents (Education Ministry table; vintage in catalogue)", "education_per_1000", "ratio"),
    "dira_units": ("Housing · Dira BeHanacha lottery units, all years in file (historical; continuation lotteries can double-count)", "dira_units_total", "count"),
    "lightrail_km": ("Transport · Distance to nearest light-rail station, existing or planned (MOT)", "nearest_lightrail_km", "km"),
    "air_station_km": ("Environment · Distance to nearest air-quality station (station list; vintage in catalogue)", "nearest_air_station_km", "km"),
    "plans_total": ("Housing · Online planning applications here (XPLAN, 2011+; plan ≠ approval)", "plans_total", "count"),
    "plan_units": ("Housing · Housing-unit change written in plans (XPLAN; can double-count)", "plan_housing_units_delta", "count"),
}
MEASURE_COLUMNS = tuple({col for _, col, _ in MEASURES.values() if col})

# Measure picker groups, in display order. Every MEASURES key is in exactly
# one group; the picker shows one group at a time instead of one giant list.
MEASURE_GROUPS: dict[str, tuple[str, ...]] = {
    "Founding": ("era",),
    "People": ("population2025", "age_median", "household_size", "children", "elderly", "working_age",
               "dependency", "change", "pop_growth", "pop_growth_2024", "pop_growth_2025", "density",
               "married_young", "difficulty65"),
    "Voting": ("turnout2022", "turnout_change", "largest_party_share"),
    "Money & work": ("socio2023", "socio", "degree", "wage", "worked", "top_decile",
                     "self_employed", "work_hours", "self_empl_wage",
                     "arnona_avg", "arnona_tariff", "spend_resident",
                     "own_revenue", "arnona_collection", "education_share"),
    "Housing": ("own", "rent", "cars2", "parking", "construction2025",
                "public_housing_vacant", "dira_units", "plans_total",
                "plan_units"),
    "Health": ("hospital_km", "pharmacies"),
    "Education": ("education_per_1000",),
    "Transport": ("rail_km", "lightrail_km", "bus_stops", "bus_routes",
                  "ben_gurion_km"),
    "Environment & safety": ("parks_near", "beach_km", "air_station_km"),
    "Place": ("elevation", "periph2020"),
}


def measure_scale(df: pd.DataFrame, colour_by: str):
    """(low, high) for the colour ramp: 5th–95th percentile, so one huge
    city does not wash out every village. None when there is no data."""
    _, col, _ = MEASURES.get(colour_by, MEASURES["era"])
    if not col or col not in df.columns:
        return None
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return None
    lo, hi = float(values.quantile(0.05)), float(values.quantile(0.95))
    return (lo, hi if hi > lo else lo + 1)


# Valence direction per measure. Higher = green for these; lower = green
# for the second set. Every other measure is neutral (solid blue, low->high).
# Sensitive aggregates (religion/origin/aliyah/safety, incl. foreign
# residents) are card/compare only: never in MEASURES, never coloured/ranked.
HIGHER_GREEN = frozenset({
    "socio", "socio2023", "degree", "wage", "self_empl_wage", "worked",
    "top_decile", "own_revenue", "arnona_collection", "periph2020",
    "bus_stops", "bus_routes", "parks_near", "pharmacies", "education_per_1000",
})
LOWER_GREEN = frozenset({
    "arnona_avg", "arnona_tariff", "dependency", "difficulty65",
    "rail_km", "lightrail_km", "ben_gurion_km", "beach_km", "hospital_km",
    "air_station_km",
})


def measure_direction(colour_by: str) -> str:
    """'higher_green' | 'lower_green' | 'neutral' for a colour-by measure."""
    if colour_by in HIGHER_GREEN:
        return "higher_green"
    if colour_by in LOWER_GREEN:
        return "lower_green"
    return "neutral"


def measure_colour(value, scale, colour_by: str = "") -> list[int]:
    """Solid fill for one value. Valence measures: canonical green<->red in
    the stated direction. Neutral measures: solid blue, low -> high.
    Grey (#8a8a8a) for no data."""
    if value is None or scale is None or pd.isna(value):
        return rgb(NO_DATA)
    lo, hi = scale
    frac = min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))
    direction = measure_direction(colour_by)
    if direction == "neutral":
        return rgb(NEUTRAL_RAMP[min(len(NEUTRAL_RAMP) - 1, int(frac * len(NEUTRAL_RAMP)))])
    if direction == "higher_green":
        frac = 1.0 - frac  # canonical ramp runs green(low) -> red(high)
    return rgb(_ramp_hex(CANONICAL_RAMP, 101)[round(frac * 100)])


def format_measure(value, kind) -> str:
    if _blank(value):
        return "—"
    if kind == "pcnt":
        return f"{float(value):.1f}%"
    if kind == "pcnt2":
        return f"{float(value):.2f}%"
    if kind == "wage":
        return f"₪{float(value):,.0f} a year"
    if kind == "children":
        return f"{float(value):.1f}"
    if kind == "metres":
        return f"{float(value):,.0f} m"
    if kind == "people":
        return f"{float(value):.1f} people"
    if kind == "years":
        return f"{float(value):.0f}"
    if kind == "cluster":
        return f"{float(value):.0f} of 10"
    if kind == "count":
        return f"{float(value):,.0f}"
    if kind == "ils":
        return f"₪{float(value):,.0f}"
    if kind == "ils_m2":
        return f"₪{float(value):,.2f} per m²"
    if kind == "km":
        return f"{float(value):,.1f} km"
    if kind == "ratio":
        return f"{float(value):.2f}"
    if kind == "index":
        return f"{float(value):.1f}"
    if kind == "temp":
        return f"{float(value):.1f}°C"
    if kind == "rain":
        return f"{float(value):,.0f} mm"
    if kind == "pp":
        return f"{float(value):+.1f} pts"
    if kind == "sexratio":
        return f"{float(value):.0f} per 100 women"
    if kind == "hours":
        return f"{float(value):.1f} hrs/week"
    return f"{value}"


def socio_colour(cluster) -> list[int]:
    if cluster is None or pd.isna(cluster) or not 1 <= int(cluster) <= 10:
        return rgb(NO_DATA)
    return rgb(SOCIO_RAMP[int(cluster) - 1])


# Hover card row labels, in display order.
TOOLTIP_ROWS = (
    "Kind",
    "Area",
    "Founded",
    "Era",
    "Year source",
    "Founded by",
    "Population",
    "Local authority",
    "Socioeconomic cluster",
    "Movement",
    "Religion",
    "District",
    "Elevation",
    "Median age (2022)",
    "Household size (2022)",
    "Aged 0–19 / 65+ (2022)",
    "Academic degree (2022)",
    "Median wage (2022)",
    "Own / rent (2022)",
    "Worked in past year (2022)",
    "Population change since 2008 (2022)",
    "Outline",
)


def _blank(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return value == ""


def tooltip_lines(p: dict) -> dict[str, str]:
    """Plain-text hover card lines: tt_names, then tt_1.. in TOOLTIP_ROWS order.

    The map escapes what it substitutes, so these are text, not HTML. A row
    with nothing to say is an empty string and takes no space.
    """
    founded = p.get("founded_text") or "year not recorded"
    year_source = p.get("year_source") or ("" if p.get("founded_text") else "none in open data")
    population = p.get("population")
    if not _blank(population):
        population = f"{int(population):,}"
        if p.get("population_source"):
            population += f" ({p['population_source']})"
    socio = p.get("socio_cluster")
    if not _blank(socio):
        socio = f"{int(socio)} of 10"
        if not _blank(p.get("socio_source")):
            socio += f" ({p['socio_source']})"
    founder = p.get("founded_by")
    if not _blank(founder):
        # Founders come only from Wikidata "founded by" (build.py); say so
        # beside the name, as the founding year already carries its source.
        founder = f"{founder} (Wikidata)"
    outline = p.get("outline")
    if isinstance(outline, str) and outline.startswith("Approximate"):
        outline = (
            "Approximate circle \u2014 approximate location, not a boundary "
            "(no OpenStreetMap outline matched)"
        )
    elif isinstance(outline, str):
        outline = outline.replace("OSM", "OpenStreetMap")
    kind = p.get("type") or ""
    if p.get("family") and p.get("family") not in kind:
        kind = f"{p['family']} ({kind})" if kind else p["family"]
    district = "" if _blank(p.get("district")) else str(p["district"])
    if not _blank(p.get("subdistrict")) and p["subdistrict"] != district:
        district = f"{district} · {p['subdistrict']} subdistrict" if district else str(p["subdistrict"])
    def _pair(a, b):
        left = "—" if _blank(p.get(a)) else f"{float(p[a]):.1f}%"
        right = "—" if _blank(p.get(b)) else f"{float(p[b]):.1f}%"
        return "" if left == right == "—" else f"{left} / {right}"
    ages = _pair("age_0_19_pcnt", "age_65_plus_pcnt")
    tenure = _pair("own_home_pcnt", "rent_home_pcnt")
    values = (
        kind,
        p.get("region"),
        founded,
        p.get("era"),
        year_source,
        founder,
        population,
        p.get("local_authority"),
        socio,
        p.get("movement"),
        p.get("religion"),
        district,
        format_measure(p.get("elevation_m"), "metres") if not _blank(p.get("elevation_m")) else "",
        format_measure(p.get("age_median"), "years") if not _blank(p.get("age_median")) else "",
        format_measure(p.get("household_size_avg"), "people")
        if not _blank(p.get("household_size_avg"))
        else "",
        ages,
        format_measure(p.get("academic_degree_pcnt"), "pcnt")
        if not _blank(p.get("academic_degree_pcnt"))
        else "",
        format_measure(p.get("employee_median_annual_wage"), "wage")
        if not _blank(p.get("employee_median_annual_wage"))
        else "",
        tenure,
        format_measure(p.get("worked_past_year_pcnt"), "pcnt")
        if not _blank(p.get("worked_past_year_pcnt")) else "",
        format_measure(p.get("change_since_2008_pcnt"), "pcnt")
        if not _blank(p.get("change_since_2008_pcnt")) else "",
        outline,
    )
    lines = {
        "tt_names": " · ".join(n for n in (p.get("name_he"), p.get("name_ar")) if n),
        # Split so the tooltip can tag each name with its language/direction.
        "tt_name_he": "" if _blank(p.get("name_he")) else str(p["name_he"]),
        "tt_name_ar": "" if _blank(p.get("name_ar")) else str(p["name_ar"]),
    }
    for i, (label, value) in enumerate(zip(TOOLTIP_ROWS, values, strict=True), start=1):
        lines[f"tt_{i}"] = "" if _blank(value) else f"{label}: {value}"
    return lines


def subset(
    collection: dict, keep: pd.Series, colour_by: str = "era", scale=None
) -> dict:
    """The features that pass `keep`, each with `fill` set for the chosen colouring."""
    _, measure_col, _ = MEASURES.get(colour_by, MEASURES["era"])
    features = []
    for feature, ok in zip(collection["features"], keep.tolist(), strict=True):
        if not ok:
            continue
        # Only what the tooltip/legend needs goes to the browser; the full
        # town record stays server-side in the dataframe.
        src = feature["properties"]
        props = {"name": src.get("name"), "key": src.get("key")}
        if colour_by in ("socio", "socio2023"):
            props["fill"] = socio_colour(src.get(measure_col))
        elif measure_col:
            props["fill"] = measure_colour(src.get(measure_col), scale, colour_by)
        else:
            props["fill"] = ERA_FILL.get(src.get("era"), src["colour"])
        features.append({**feature, "properties": props})
    return {"type": "FeatureCollection", "features": features}


def place_index(df: pd.DataFrame, collection: dict, base_labels: dict) -> dict:
    """Picker/compare index over every place, built once and reused.

    Ordered keys and rows by key (name, region, key order), the
    HE+EN base labels, and a coordinate suffix for places whose name
    is shared, so shown duplicates can be told apart by position
    (three West Bank villages called Rafat share region and kind too).
    Building this per rerun meant iterrows over every row, a centroid
    loop over every polygon and fresh autocomplete labels on every
    search; place_labels() now filters the shown subset from it.
    """
    ordered = df.sort_values(["name", "region", "key"])
    by_key = {str(r["key"]): r for _, r in ordered.iterrows()}
    names = {str(r["key"]): str(r["name"]) for _, r in ordered.iterrows()}
    duplicated = set(df["name"].value_counts().loc[lambda c: c > 1].index)
    suffixes: dict[str, str] = {}
    if duplicated:
        for feature in collection["features"]:
            props = feature["properties"]
            if names.get(str(props["key"])) not in duplicated:
                continue
            geom = feature["geometry"]
            ring = (geom["coordinates"][0] if geom["type"] == "Polygon"
                    else geom["coordinates"][0][0])
            lat = sum(pt[1] for pt in ring) / len(ring)
            lon = sum(pt[0] for pt in ring) / len(ring)
            suffixes[str(props["key"])] = f" ({lat:.2f}°N {lon:.2f}°E)"
    return {
        "ordered_keys": list(by_key),
        "by_key": by_key,
        "base_labels": base_labels,
        "coord_suffixes": suffixes,
        "names": names,
    }


def place_labels(index: dict, shown: pd.DataFrame):
    """(keys in index order, rows by key, labels) for the shown subset.

    Same labels the picker always showed: the base HE+EN label, plus
    coordinates only when a same-name place is also shown.
    """
    shown_keys = set(shown["key"].astype(str))
    keys = [k for k in index["ordered_keys"] if k in shown_keys]
    name_counts = shown["name"].value_counts()
    labels = {}
    for key in keys:
        label = index["base_labels"].get(key, index["names"].get(key, key))
        if name_counts.get(index["names"].get(key), 0) > 1:
            label += index["coord_suffixes"].get(key, "")
        labels[key] = label
    return keys, {k: index["by_key"][k] for k in keys}, labels


def year_stats(df: pd.DataFrame) -> dict:
    """Counts behind the headline and the per-year chart.

    The median is the middle recorded year on the chart, which starts at FIRST_YEAR.
    Undated places and BCE years are counted separately so they are not dropped from the story.
    """
    founded = df["founded"] if "founded" in df.columns else pd.Series(dtype="float")
    dated = pd.to_numeric(founded, errors="coerce").dropna()
    on_chart = dated[dated >= FIRST_YEAR]
    before = dated[dated < FIRST_YEAR]
    gaza = 0
    if "region" in df.columns:
        gaza = int(df["region"].fillna("").eq("Gaza Strip").sum())
    return {
        "shown": int(len(df)),
        "undated": int(len(df) - len(dated)),
        "bce": int((before < 0).sum()),
        "before_chart": int(len(before)),
        "on_chart": int(len(on_chart)),
        "median_on_chart": int(on_chart.median()) if len(on_chart) else None,
        "gaza": gaza,
    }


def era_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Localities per era, in era order, with each era's colour."""
    counts = df["era"].value_counts()
    rows = [
        {"era": era.label, "hex": era.hex, "count": int(counts.get(era.label, 0))}
        for era in (*ERAS, UNDATED)
    ]
    return pd.DataFrame(rows)


# Rich place card: (label, property, format kind). National column comes from
# the census national row in cbs_town_info.json meta.
TOWN_CARD = (
    ("Median age", "age_median", "years"),
    ("Aged 0–19", "age_0_19_pcnt", "pcnt"),
    ("Aged 65+", "age_65_plus_pcnt", "pcnt"),
    ("Average household size", "household_size_avg", "people"),
    ("Households with children 0–5", "households_children_0_5_pcnt", "pcnt"),
    ("Children born per woman (so far)", "children_born_avg", "children"),
    ("Academic degree (15+)", "academic_degree_pcnt", "pcnt"),
    ("Worked in past year (15+)", "worked_past_year_pcnt", "pcnt"),
    ("Workers who work outside the locality", "work_outside_locality_pcnt", "pcnt"),
    ("Median employee wage", "employee_median_annual_wage", "wage"),
    ("Households who own their home", "own_home_pcnt", "pcnt"),
    ("Households who rent their home", "rent_home_pcnt", "pcnt"),
    ("Households without a car", "households_no_car_pcnt", "pcnt"),
    ("Population change since 2008 census", "change_since_2008_pcnt", "pcnt"),
)


_national_cache: dict | None = None


def national_census() -> dict | None:
    """Israel-as-a-whole census row, read once."""
    global _national_cache
    if _national_cache is None:
        _national_cache = (load_town_info().get("meta") or {}).get("national_census_2022") or {}
    return _national_cache or None


def town_card_rows(p: dict, national: dict | None) -> list[tuple[str, str, str]]:
    """(label, this place, Israel) for every census figure CBS publishes here."""
    rows = []
    for label, col, kind in TOWN_CARD:
        if _blank(p.get(col)):
            continue
        rows.append(
            (
                label,
                format_measure(p.get(col), kind),
                format_measure((national or {}).get(col), kind),
            )
        )
    return rows


def rankings(
    df: pd.DataFrame, colour_by: str, n: int = 10, min_population: int = 2000
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Top and bottom places for a measure, with a population floor so a
    30-person village with a freak percentage does not top every list.
    Returns (top, bottom, places_with_data_after_floor)."""
    _, col, _ = MEASURES.get(colour_by, MEASURES["era"])
    if not col or col not in df.columns:
        return df.iloc[0:0], df.iloc[0:0], 0
    values = pd.to_numeric(df[col], errors="coerce")
    pop = pd.to_numeric(df.get("population"), errors="coerce")
    eligible = df[values.notna() & (pop >= min_population)].copy()
    eligible["_value"] = values[eligible.index]
    eligible = eligible.sort_values(["_value", "name"], ascending=[False, True])
    return eligible.head(n), eligible.tail(n).iloc[::-1], len(eligible)


# Grouped place card beyond the census table: group -> (label, field, kind).
# Fields come from data/extra/*.json (EXTRA_FIELDS) or the census attach.
CARD_GROUPS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "People — more (Census 2022 unless labelled)": (
        ("Population, census day 2022", "census_pop_total_2022", "count"),
        ("Households, census day 2022", "census_households_2022", "count"),
        ("Population 2017 (CBS estimate)", "pop_2017", "count"),
        ("Population 2023 (CBS, provisional)", "pop_2023", "count"),
        ("Population growth 2017–2023", "pop_change_2017_2023_pcnt", "pcnt"),
        ("Population end-2023 (CBS, final)", "pop_2023_final", "count"),
        ("Population end-2024 (CBS estimate)", "pop_2024", "count"),
        ("Population end-2025 (CBS estimate)", "pop_2025", "count"),
        ("Population growth 2023–2024", "pop_growth_2023_2024_pcnt", "pcnt"),
        ("Population growth 2024–2025", "pop_growth_2024_2025_pcnt", "pcnt"),
        ("Men per 100 women", "sex_ratio_m_per_100f", "sexratio"),
        ("Median age, men", "age_median_male", "years"),
        ("Median age, women", "age_median_female", "years"),
        ("Aged 20–64", "age_20_64_pcnt", "pcnt"),
        ("Dependents per 1,000 working-age", "dependency_ratio", "count"),
        ("Population density (CBS measure)", "pop_density", "count"),
        ("Married at 18–34", "married_18_34_pcnt", "pcnt"),
        ("Married at 45–54", "married_45_54_pcnt", "pcnt"),
        ("Median marriage age, men", "marriage_age_median_male", "years"),
        ("Median marriage age, women", "marriage_age_median_female", "years"),
        ("Households with 18–24-year-olds", "households_young_18_24_pcnt", "pcnt"),
        ("Foreign residents", "foreigners_pcnt", "pcnt"),
        ("Residents in institutions", "institutional_residents_pcnt", "pcnt"),
        ("Difficulty in daily functioning, age 5+", "difficulty_age5plus_pcnt", "pcnt"),
        ("Difficulty in daily functioning, age 65+", "difficulty_age65plus_pcnt", "pcnt"),
    ),
    "Aliyah & origin (Census 2022, Jewish population; blank where CBS does not publish)": (
        ("Jews born in Israel", "jews_born_israel_pcnt", "pcnt"),
        ("Jews born abroad", "jews_born_abroad_pcnt", "pcnt"),
        ("Made aliyah since 2002", "aliya_2002_plus_pcnt", "pcnt"),
        ("Made aliyah since 2010", "aliya_2010_plus_pcnt", "pcnt"),
        ("Origin: Israel", "origin_israel_pcnt", "pcnt"),
        ("Origin: Asia", "origin_asia_pcnt", "pcnt"),
        ("Origin: Africa", "origin_africa_pcnt", "pcnt"),
        ("Origin: Europe", "origin_europe_pcnt", "pcnt"),
        ("Origin: America", "origin_america_pcnt", "pcnt"),
    ),
    "New olim arrivals (Ministry of Aliyah & Integration, absorption locality on arrival, 2015–2025; card/compare only)": (
        ("Olim who first settled here, 2015–2025", "olim_arrivals_2015_2025", "count"),
        ("Olim who first settled here, 2022–2025", "olim_arrivals_2022_2025", "count"),
        ("Olim who first settled here, 2025 (blank if suppressed <5)", "olim_arrivals_2025", "count"),
        ("Share of Israel's 2015–2025 olim (derived)", "olim_share_israel_2015_2025_pcnt", "pcnt2"),
        ("Origin mix 2015–2025: Russia", "olim_origin_russia_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Ukraine", "olim_origin_ukraine_pcnt", "pcnt"),
        ("Origin mix 2015–2025: USA", "olim_origin_usa_pcnt", "pcnt"),
        ("Origin mix 2015–2025: France", "olim_origin_france_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Belarus", "olim_origin_belarus_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Ethiopia", "olim_origin_ethiopia_pcnt", "pcnt"),
        ("Origin mix 2015–2025: UK", "olim_origin_uk_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Argentina", "olim_origin_argentina_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Brazil", "olim_origin_brazil_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Canada", "olim_origin_canada_pcnt", "pcnt"),
        ("Origin mix 2015–2025: South Africa", "olim_origin_south_africa_pcnt", "pcnt"),
        ("Origin mix 2015–2025: Georgia", "olim_origin_georgia_pcnt", "pcnt"),
        ("Origin mix 2015–2025: other origins", "olim_origin_other_pcnt", "pcnt"),
        ("Why blank / suppression", "olim_note_text", "text"),
    ),
    "Community (official CBS aggregates)": (
        ("Majority religion (CBS)", "religion_majority_he", "text"),
        ("Most common household religiosity (CBS)", "religiosity_mode_he", "text"),
        ("Municipal status (CBS 2023)", "municipal_status_he", "text"),
        ("Israelis, 2023 (provisional)", "pop_2023_israelis", "count"),
        ("Jews and others, 2023 (provisional)", "pop_2023_jews_and_others", "count"),
        ("Arabs, 2023 (provisional)", "pop_2023_arabs", "count"),
        ("Foreigners, 2023 (provisional)", "pop_2023_foreigners", "count"),
    ),
    "Voting — Knesset (Central Elections Committee, local polling stations)": (
        ("Turnout 2022, local polling stations", "turnout_2022_pcnt", "pcnt"),
        ("Turnout 2013, local polling stations", "turnout_2013_pcnt", "pcnt"),
        ("Turnout change 2013–2022", "turnout_change_2013_2022_pp", "pp"),
        ("Eligible voters registered here, 2022", "eligible_voters_2022", "count"),
        ("Largest party 2022", "largest_party_2022_text", "text"),
        ("Largest party share 2022", "largest_party_2022_share_pcnt", "pcnt"),
        ("Top parties 2022 (share of valid votes here)", "top_parties_2022_text", "text"),
        ("Turnout 2009, local polling stations", "turnout_2009_pcnt", "pcnt"),
        ("Turnout 2003, local polling stations", "turnout_2003_pcnt", "pcnt"),
        ("Largest party 2003", "largest_party_2003_text", "text"),
        ("Top parties 2003 (share of valid votes here)", "top_parties_2003_text", "text"),
        ("Turnout by election (2003–2022; 2006 not joinable by code)", "turnout_trend_text", "text"),
    ),
    "Local elections 2024 cycle (Reshumot final notices; authority-wide, no turnout published)": (
        ("Result is for", "municipal_scope_text", "text"),
        ("Election date", "municipal_election_date", "text"),
        ("Mayor / council head winner", "municipal_mayor_winner_he", "text"),
        ("How decided", "municipal_mayor_how_text", "text"),
        ("Winner votes (final round)", "municipal_mayor_winner_votes", "count"),
        ("Winner share of valid votes (final round)", "municipal_mayor_winner_share_pcnt", "pcnt"),
        ("Mayoral voters (final round)", "municipal_mayor_voters", "count"),
        ("Mayoral valid votes (final round)", "municipal_mayor_valid", "count"),
        ("Mayoral invalid votes (final round)", "municipal_mayor_invalid", "count"),
        ("Winning council list", "municipal_winning_list_he", "text"),
        ("Winning list letters", "municipal_winning_list_letters", "text"),
        ("Winning list votes", "municipal_winning_list_votes", "count"),
        ("Winning list seats", "municipal_winning_list_seats", "count"),
        ("Council seats total", "municipal_council_seats_total", "count"),
        ("Top council lists (votes, seats)", "municipal_top_lists_text", "text"),
        ("Council voters", "municipal_council_voters", "count"),
        ("Council valid votes", "municipal_council_valid", "count"),
        ("Council invalid votes", "municipal_council_invalid", "count"),
        ("Source", "municipal_source_text", "text"),
        ("Note", "municipal_note_text", "text"),
    ),
    "Municipal money (audited reports 2025; council-level where labelled)": (
        ("Figures are for", "authority_relation_text", "text"),
        ("Local authority", "authority_name_he", "text"),
        ("Average residential arnona charged 2025", "arnona_avg_2025_ils_m2", "ils_m2"),
        ("Average residential arnona charged 2023", "arnona_avg_2023_ils_m2", "ils_m2"),
        ("Residential arnona tariff, median zone", "arnona_tariff_median_ils_m2", "ils_m2"),
        ("Tariff year", "arnona_tariff_year", "count"),
        ("Arnona collection rate", "arnona_collection_pcnt", "pcnt"),
        ("Municipal spend per resident 2025", "spend_per_resident_2025_ils", "ils"),
        ("Municipal spend per resident 2024", "spend_per_resident_2024_ils", "ils"),
        ("Own-revenue share of budget", "own_revenue_share_pcnt", "pcnt"),
        ("Education share of spend", "education_share_pcnt", "pcnt"),
        ("Welfare share of spend", "welfare_share_pcnt", "pcnt"),
        ("Accumulated deficit, % of revenue", "accumulated_deficit_pcnt", "pcnt"),
        ("Loan burden, % of revenue", "loan_burden_pcnt", "pcnt"),
        ("Dwelling starts 2025 (CBS Table A towns only)", "construction_starts_2025", "count"),
        ("Dwelling starts 2022 (CBS Table A towns only)", "construction_starts_2022", "count"),
    ),
    "Transport & place (straight-line distances; MOT GTFS Dec 2026, OSM)": (
        ("Nearest rail station", "nearest_rail_name", "text"),
        ("Distance to nearest rail station", "nearest_rail_km", "km"),
        ("Bus stops in/near town", "bus_stops", "count"),
        ("Bus route numbers calling here", "bus_routes_count", "count"),
        ("Some bus routes", "bus_routes_sample_text", "text"),
        ("Distance to Ben Gurion Airport", "ben_gurion_km", "km"),
        ("Nearest airport", "nearest_airport_name", "text"),
        ("Distance to nearest airport", "nearest_airport_km", "km"),
        ("Nearest port", "nearest_port_name", "text"),
        ("Distance to nearest port", "nearest_port_km", "km"),
        ("Nearest light-rail station, existing or planned (MOT)", "nearest_lightrail_name_he", "text"),
        ("Distance to nearest light-rail station (existing or planned)", "nearest_lightrail_km", "km"),
        ("That station's line", "nearest_lightrail_line_en", "text"),
        ("That station's MOT status (may lag openings)", "nearest_lightrail_status", "text"),
        ("Nearest motorway junction", "nearest_junction_name", "text"),
        ("Distance to nearest motorway junction", "nearest_junction_km", "km"),
    ),
    "Environment (OpenStreetMap named places)": (
        ("Named parks/reserves within 10 km", "parks_near_10km", "count"),
        ("Nearest park/reserve", "nearest_park_name", "text"),
        ("Distance to nearest park/reserve", "nearest_park_km", "km"),
        ("Nearest beach", "nearest_beach_name", "text"),
        ("Distance to nearest beach", "nearest_beach_km", "km"),
        ("Nearest air-quality monitoring station (list only, no readings)", "nearest_air_station_name_he", "text"),
        ("Distance to nearest air-quality station", "nearest_air_station_km", "km"),
        ("Air-quality stations within 10 km", "air_stations_within_10km", "count"),
    ),
    "Place indices (CBS; socio 2023 formula changed vs 2019 — moves are not pure change)": (
        ("Socioeconomic cluster 2023 (1 = lowest, 10 = highest)", "socio2023_cluster", "cluster"),
        ("Socioeconomic decile 2023", "socio2023_decile", "cluster"),
        ("Socioeconomic index value 2023", "socio2023_value", "ratio"),
        ("Socioeconomic rank 2023 (see basis; ranks not comparable across bases)", "socio2023_rank", "count"),
        ("Rank is among", "socio2023_rank_of", "count"),
        ("Rank basis (authority or regional-council locality)", "socio2023_basis", "text"),
        ("Peripherality index 2020 (higher = more central)", "periph2020_value", "ratio"),
        ("Peripherality cluster 2020 (1 = most peripheral)", "periph2020_cluster", "cluster"),
        ("Peripherality rank 2020 of 1,213", "periph2020_rank", "count"),
        ("Distance to Tel Aviv district boundary (CBS peripherality input)", "periph2020_distance_tlv_km", "km"),
    ),
    "Education institutions (Education Ministry table; includes kindergartens/daycare)": (
        ("Institutions here, all kinds", "education_institutions_total", "count"),
        ("Serving kindergarten age", "education_kindergartens", "count"),
        ("Serving elementary", "education_elementary", "count"),
        ("Serving middle school", "education_middle", "count"),
        ("Serving high school", "education_high", "count"),
        ("Special-education institutions", "education_special", "count"),
        ("Institutions per 1,000 residents", "education_per_1000", "ratio"),
    ),
    "Housing lotteries & planning (historical lotteries; a plan is not a building approval)": (
        ("Dira BeHanacha lotteries here, all years in file (none open in file)", "dira_lotteries_total", "count"),
        ("Lottery housing units here, all years in file (continuation lotteries can double-count)", "dira_units_total", "count"),
        ("Subscribers per lottery unit", "dira_subscribers_per_unit", "ratio"),
        ("Median lottery price per m²", "dira_median_price_m2_ils", "ils_m2"),
        ("Online planning applications here (XPLAN, filed 2011+)", "plans_total", "count"),
        ("…of which approved", "plans_approved", "count"),
        ("…of which in process", "plans_in_process", "count"),
        ("Housing-unit change written in those plans (can double-count amendments)", "plan_housing_units_delta", "count"),
        ("Authorised units in those plans", "plan_authorised_units", "count"),
        ("Latest plan update in source", "plan_latest_update_text", "text"),
    ),
    "Safety — aggregate counts, read the notes (not a league table)": (
        ("Police-investigated road accidents here, 5 years to Oct 2026", "road_accidents_5y_count", "count"),
        ("People killed in road accidents here, 5 years", "road_dead_5y_count", "count"),
        ("Severely injured, 5 years", "road_severely_injured_5y_count", "count"),
        ("All injured, 5 years", "road_injured_5y_count", "count"),
        ("Pedestrians injured, 5 years", "road_pedestrians_injured_5y_count", "count"),
        ("Police investigation files by place of offence, 2025", "crime_files_2025_count", "count"),
        ("Investigation files per 1,000 residents, 2025", "crime_files_per_1000", "ratio"),
    ),
    "Housing & health — more": (
        ("Public-housing stock units (2025)", "public_housing_stock_units", "count"),
        ("Vacant public-housing units (2025)", "public_housing_vacant_units", "count"),
        ("Households with parking (Census 2022)", "parking_pcnt", "pcnt"),
        ("Computers per household (Census 2022)", "computers_per_household_avg", "ratio"),
        ("Hospitals mapped in OpenStreetMap in town", "hospitals_mapped_count", "count"),
        ("Pharmacies mapped in OpenStreetMap in town", "pharmacies_mapped_count", "count"),
        ("Clinics/doctors mapped in OpenStreetMap in town", "clinics_mapped_count", "count"),
        ("Nearest mapped hospital (OSM; may be specialist/private)", "nearest_mapped_hospital_name", "text"),
        ("Distance to nearest mapped hospital", "nearest_mapped_hospital_km", "km"),
        ("Community trauma-treatment centres (Health Ministry)", "trauma_centres_count", "count"),
    ),
    "Money & work — more (Census 2022)": (
        ("Employed (CBS census measure)", "employed_pcnt", "pcnt"),
        ("Self-employed", "self_employed_pcnt", "pcnt"),
        ("Average work week", "work_hours_week_avg", "hours"),
        ("Worked at age 15–17", "worked_age15_17_pcnt", "pcnt"),
        ("Employees in top wage decile", "employees_top_decile_pcnt", "pcnt"),
        ("Median self-employed wage", "self_empl_median_wage", "wage"),
        ("Self-employed in top income decile", "self_empl_top_decile_pcnt", "pcnt"),
        ("Households with 2+ cars", "households_2plus_cars_pcnt", "pcnt"),
    ),
}


def grouped_card_rows(
    p: dict, national: dict | None = None
) -> dict[str, list[tuple[str, str, str]]]:
    """{group: [(label, this place, Israel)]} for every published figure."""
    out: dict[str, list[tuple[str, str, str]]] = {}
    for group, rows in CARD_GROUPS.items():
        got = []
        for label, col, kind in rows:
            if _blank(p.get(col)):
                continue
            if kind == "text":
                got.append((label, str(p[col]), "—"))
            else:
                got.append(
                    (
                        label,
                        format_measure(p.get(col), kind),
                        format_measure((national or {}).get(col), kind),
                    )
                )
        if got:
            out[group] = got
    return out


# ------------------------------------------------------------------ compare shortlist
COMPARE_MAX = 3


def shortlist_keys(raw, valid, limit: int = COMPARE_MAX) -> list[str]:
    """Read a shared compare link (?cmp=key,key,key) into held keys, in order, max `limit`."""
    if not raw:
        return []
    valid = set(valid)
    out: list[str] = []
    for part in str(raw).replace(";", ",").split(","):
        k = part.strip()
        if k in valid and k not in out:
            out.append(k)
        if len(out) >= limit:
            break
    return out


def shortlist_param(keys, limit: int = COMPARE_MAX) -> str:
    """Keys as they go in the page address; "" means the parameter is dropped."""
    kept: list[str] = []
    for k in keys:
        k = str(k).strip()
        if k and k not in kept:
            kept.append(k)
    return ",".join(kept[:limit])


def compare_table(index: dict, keys) -> list[list[str]]:
    """Rows for the compare tray: measure, then one value per place.

    A figure that is not published stays a dash, never zero. There is no score
    and no rank column; sensitive aggregates sit as plain figures beside the rest.
    """
    keys = [str(k) for k in keys if str(k) in index]
    rows: list[list[str]] = []
    for group, card_rows in CARD_GROUPS.items():
        for label, col, kind in card_rows:
            vals = []
            for k in keys:
                v = index[k].get(col)
                vals.append(
                    str(v) if kind == "text" and not _blank(v) else format_measure(v, kind)
                )
            if any(v != "—" for v in vals):
                rows.append([f"{group} · {label}", *vals])
    for label, col, kind in TOWN_CARD:
        vals = [format_measure(index[k].get(col), kind) for k in keys]
        if any(v != "—" for v in vals):
            rows.append([f"Census 2022 · {label}", *vals])
    return rows
