"""Load the built GeoJSON and slice it for the app. No Streamlit here."""

from __future__ import annotations

import gzip
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from eras import ERAS, UNDATED, rgb

DATA = Path(__file__).resolve().parent / "data" / "localities.geojson.gz"
TOWN_INFO = Path(__file__).resolve().parent / "data" / "cbs_town_info.json"
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import geo_client
except ImportError:  # container image: only this folder is there, so the file is read
    geo_client = None
try:
    from shared import towns
except ImportError:  # no shared package: no shadow compare, the file is read
    towns = None

# The slider's floor. Anything founded earlier counts as this year.
FIRST_YEAR = 1800

# Socioeconomic cluster 1 (lowest) .. 10 (highest), one blue ramp dim -> bright (brighter = better off, readable on a dark map).
SOCIO_RAMP = (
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
NO_DATA = UNDATED.hex
# The built data bakes in colours from an older palette; the era label picks the current one.
ERA_FILL = {e.label: rgb(e.hex) for e in (*ERAS, UNDATED)}


def built_at(path: Path = DATA) -> datetime:
    """When the data file was built, from the time gzip stamps inside it.

    The file's own mtime is only the date of the last checkout or copy."""
    with path.open("rb") as f:
        stamp = int.from_bytes(f.read(8)[4:8], "little")
    return datetime.fromtimestamp(stamp or path.stat().st_mtime, ZoneInfo("Asia/Jerusalem"))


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


def load(path: Path = DATA) -> dict:
    """The localities layer: the shared geo server, else geo.sqlite, else the file.

    Core towns are shadow-compared only (ZIONDATA_TOWNS_SOURCE=shadow|core):
    the 1,708 localities carry founding years, population and outlines core
    does not have, and no osm_id join key, so the file is always what is
    served here. See shared/towns.py. Rich CBS town facts are then joined
    from cbs_town_info.json by locality code.
    """
    if geo_client is not None and path == DATA:
        collection = geo_client.layer(
            "mapping_aliyah_localities", fallback=lambda: _read(path), source=path
        )
    else:
        collection = _read(path)
    if towns is not None and path == DATA:
        towns.mapping_shadow(collection)  # logs the diff; never raises, never serves
    return _attach_town_info(collection, load_town_info())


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
    return df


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
}
MEASURE_COLUMNS = tuple({col for _, col, _ in MEASURES.values() if col})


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


def measure_colour(value, scale) -> list[int]:
    """Dim blue (low) to bright (high), the socio ramp; grey for no data."""
    if value is None or scale is None or pd.isna(value):
        return rgb(NO_DATA)
    lo, hi = scale
    frac = min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))
    return rgb(SOCIO_RAMP[min(len(SOCIO_RAMP) - 1, int(frac * len(SOCIO_RAMP)))])


def format_measure(value, kind) -> str:
    if _blank(value):
        return "—"
    if kind == "pcnt":
        return f"{float(value):.1f}%"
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
    if value is None or value == "":
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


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
        p.get("founded_by"),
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
        p.get("outline"),
    )
    lines = {"tt_names": " · ".join(n for n in (p.get("name_he"), p.get("name_ar")) if n)}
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
        props = dict(feature["properties"])
        if colour_by == "socio":
            props["fill"] = socio_colour(props.get("socio_cluster"))
        elif measure_col:
            props["fill"] = measure_colour(props.get(measure_col), scale)
        else:
            props["fill"] = ERA_FILL.get(props.get("era"), props["colour"])
        features.append({**feature, "properties": props})
    return {"type": "FeatureCollection", "features": features}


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
