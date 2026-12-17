"""Load the built GeoJSON and slice it for the app. No Streamlit here."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import overdata
import pandas as pd
from demographics import COMMUNITIES
from eras import ERAS, UNDATED, rgb

DATA = Path(__file__).resolve().parent / "data" / "localities.geojson.gz"

# The slider's floor. Anything founded earlier counts as this year.
FIRST_YEAR = 1800
NO_COMMUNITY = "No open data"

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
# Community colours (validated apart on the dark map); the fallback grey is "no open data".
COMMUNITY_COLOURS = {
    "Jewish": "#4a8ee0",
    "Muslim Arab": "#2fa36b",
    "Christian Arab": "#e0b341",
    "Druze": "#d9573f",
    "Bedouin": "#b07be0",
    "Circassian": "#3cc4c4",
    "Other or mixed": "#e58bb3",
}
# Arab share of residents, 0 to 100 per cent, one green ramp dim -> bright.
ARAB_RAMP = ("#1c3b2e", "#1f5a41", "#238055", "#2fa36b", "#52c88a", "#8fe3b4")
NO_DATA = UNDATED.hex
NO_INDUSTRY = "No data"
NO_PERIOD = "No data"
NO_ORIGIN = "No data"

# Jewish origin (CBS 2008 census, among Jews only): the largest of the five continent-of-origin
# groups. Fixed colour per group, so a group keeps its colour whatever the filters show.
ORIGIN_COLOURS = {
    "Israel": "#4a8ee0",
    "Asia": "#e0b341",
    "Africa": "#d9573f",
    "Europe": "#52c88a",
    "America & Oceania": "#b07be0",
}

# Main industry (CBS 2008 sections A to O): one fixed colour per section, so a section keeps its
# colour whatever the filters show. Short English names for the legend and filter; the full CBS
# wording is in overdata.INDUSTRY_LABELS and the hover card.
INDUSTRY_SHORT = {
    "A": "Agriculture",
    "B": "Industry",
    "C": "Electricity and water",
    "D": "Construction",
    "E": "Trade and repair",
    "F": "Hotels and food",
    "G": "Transport and comms",
    "H": "Finance and insurance",
    "I": "Real estate and business",
    "J": "Public administration",
    "K": "Education",
    "L": "Health and welfare",
    "M": "Community services",
    "N": "Household services",
    "O": "Extra-territorial bodies",
}
INDUSTRY_COLOURS = {
    "A": "#52c88a",
    "B": "#d9573f",
    "C": "#e0b341",
    "D": "#b07be0",
    "E": "#4a8ee0",
    "F": "#f08a4b",
    "G": "#3cc4c4",
    "H": "#8fe3b4",
    "I": "#e58bb3",
    "J": "#9aa5e8",
    "K": "#f2d95c",
    "L": "#ff6f91",
    "M": "#7bd0f0",
    "N": "#c9a27a",
    "O": "#d0d0ff",
}
# Founding period (Atlas of Israel), oldest to newest; lightness rises with each step.
PERIODS = ("עד 1919", "1920 - 1947", "1948 - 1967", "1968 - 1989", "1990 - 2005", "2006 - 2022")
PERIOD_LABELS = {"עד 1919": "Up to 1919"}  # English UI label; the source value is kept for filtering
PERIOD_RAMP = ("#5b3a8c", "#8a4aa8", "#b85a9c", "#e0708a", "#f5946f", "#fcc470")
# Mosques listed (Ministry of Interior list, which is incomplete): bins, one blue ramp dim -> bright.
MOSQUE_BINS = (("1", 1, 1), ("2", 2, 2), ("3–4", 3, 4), ("5 or more", 5, None))
MOSQUE_RAMP = ("#1d6f8f", "#2d97b5", "#6cc0d6", "#bfe8f2")
MOSQUE_MAX = 12
# The built data bakes in colours from an older palette; the era label picks the current one.
ERA_FILL = {e.label: rgb(e.hex) for e in (*ERAS, UNDATED)}


def load(path: Path = DATA) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


NUMERIC_COLUMNS = (
    "arab_pop",
    "jewish_other_pop",
    "foreign_pop",
    "arab_share",
    "median_age",
    "age_under_20_pct",
    "age_65_plus_pct",
    "academic_degree_pct",
    "worked_last_year_pct",
    "household_size",
    "industry_main_pct",
    "industry_second_pct",
    "mosques",
    "jew_born_israel_pct",
    "jew_born_abroad_pct",
    "jew_origin_israel_pct",
    "jew_origin_asia_pct",
    "jew_origin_africa_pct",
    "jew_origin_europe_pct",
    "jew_origin_america_pct",
    "jew_aliya_to1960_pct",
    "jew_aliya_1961_1989_pct",
    "jew_aliya_1990_2001_pct",
    "jew_aliya_2002plus_pct",
    "jewish_origin_main_pct",
)
TEXT_COLUMNS = (
    "community",
    "community_basis",
    "community_url",
    "census_religion",
    "industry_main",
    "industry_main_code",
    "industry_second",
    "industry_second_code",
    "founding_period",
    "jewish_origin_main",
)


def frame(collection: dict) -> pd.DataFrame:
    """One row per locality: the feature properties, in feature order."""
    df = pd.DataFrame([f["properties"] for f in collection["features"]])
    df["founded"] = df["founded"].astype("Int64")
    df["population"] = df["population"].astype("Int64")
    df["socio_cluster"] = df["socio_cluster"].astype("Int64")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else float("nan")
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("") if col in df.columns else ""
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
    communities: list[str] | None = None,
    arab_share: tuple[float, float] | None = None,
    industries: list[str] | None = None,
    periods: list[str] | None = None,
    min_mosques: int = 0,
    origins: list[str] | None = None,
) -> pd.Series:
    """Which rows survive the filters. Years before FIRST_YEAR count as FIRST_YEAR.

    `communities` keeps places with one of those labels; "No open data" selects places with
    none. `arab_share` is a (low, high) range in per cent and, unless it is the full 0 to 100,
    drops places with no recorded share. `industries` (section letters) and `periods` (source
    founding-period values) work like `communities`: NO_INDUSTRY / NO_PERIOD select places with
    no value, so blanks stay unless unticked. `min_mosques` above 0 keeps only places with at
    least that many mosques listed, which drops places with none listed. `origins` (the
    jewish_origin_main labels) works like `industries`; NO_ORIGIN selects places with no figure.
    """
    year = df["founded"].clip(lower=FIRST_YEAR)
    dated = year.between(years[0], years[1]).fillna(False).astype(bool)
    keep = dated | (df["founded"].isna() & include_undated)
    if families is not None:
        keep &= df["family"].isin(families)
    if regions is not None:
        keep &= df["region"].isin(regions)
    if communities is not None and "community" in df.columns:
        label = df["community"].replace("", NO_COMMUNITY)
        keep &= label.isin(communities)
    if arab_share is not None and (arab_share[0] > 0 or arab_share[1] < 100):
        keep &= df["arab_share"].between(arab_share[0], arab_share[1]).fillna(False).astype(bool)
    if industries is not None and "industry_main_code" in df.columns:
        keep &= df["industry_main_code"].replace("", NO_INDUSTRY).isin(industries)
    if periods is not None and "founding_period" in df.columns:
        keep &= df["founding_period"].replace("", NO_PERIOD).isin(periods)
    if origins is not None and "jewish_origin_main" in df.columns:
        keep &= df["jewish_origin_main"].replace("", NO_ORIGIN).isin(origins)
    if min_mosques and min_mosques > 0:
        keep &= (df["mosques"].fillna(0) >= min_mosques).astype(bool)
    return keep


def industry_colour(code) -> list[int]:
    return rgb(INDUSTRY_COLOURS.get(code or "", NO_DATA))


def origin_colour(label) -> list[int]:
    return rgb(ORIGIN_COLOURS.get(label or "", NO_DATA))


def period_colour(label) -> list[int]:
    if label in PERIODS:
        return rgb(PERIOD_RAMP[PERIODS.index(label)])
    return rgb(NO_DATA)


def mosque_bin(count) -> int | None:
    """Index into MOSQUE_BINS for a mosque count, or None when none are listed."""
    if count is None or pd.isna(count) or count < 1:
        return None
    for i, (_, low, high) in enumerate(MOSQUE_BINS):
        if count >= low and (high is None or count <= high):
            return i
    return None


def mosque_colour(count) -> list[int]:
    i = mosque_bin(count)
    return rgb(NO_DATA if i is None else MOSQUE_RAMP[i])


def arab_colour(share) -> list[int]:
    if share is None or pd.isna(share):
        return rgb(NO_DATA)
    return rgb(ARAB_RAMP[min(int(float(share) / 100 * len(ARAB_RAMP)), len(ARAB_RAMP) - 1)])


def community_colour(label) -> list[int]:
    return rgb(COMMUNITY_COLOURS.get(label or "", NO_DATA))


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
    "Founding period",
    "Founded by",
    "Population",
    "Local authority",
    "Socioeconomic cluster",
    "Movement",
    "Religion",
    "Community",
    "Mosques",
    "Arab residents",
    "Median age",
    "Academic degree",
    "Main industry",
    "Jewish origin (2008)",
    "Jewish aliya (2008)",
    "Outline",
)


def _blank(value) -> bool:
    return value is None or value == "" or (isinstance(value, float) and pd.isna(value))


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
        socio = f"{int(socio)} of 10 ({p.get('socio_source', '')})"
    kind = p.get("type") or ""
    if p.get("family") and p.get("family") not in kind:
        kind = f"{p['family']} ({kind})" if kind else p["family"]
    community = p.get("community")
    if not _blank(community) and p.get("community_basis"):
        community = f"{community} ({p['community_basis']})"
    founding_period = (
        "" if _blank(p.get("founding_period")) else f"{p['founding_period']} (Atlas of Israel; CBS year above if any)"
    )
    mosques = "" if _blank(p.get("mosques")) else f"{int(p['mosques'])} (Ministry of Interior list)"
    industry = ""
    if not _blank(p.get("industry_main_code")):
        name = p.get("industry_main") or f"section {p['industry_main_code']}"
        industry = f"{name}, {p['industry_main_pct']:.0f}% of employed (2008 census)"
        if not _blank(p.get("industry_second_code")):
            second = p.get("industry_second") or f"section {p['industry_second_code']}"
            industry += f"; then {second} {p['industry_second_pct']:.0f}%"
    origin = aliya = ""
    if not _blank(p.get("jewish_origin_main")):
        shares = " · ".join(
            f"{label.split(' ')[0]} {p[f]:.0f}%"
            for f, label in overdata.ORIGIN_GROUPS
            if not _blank(p.get(f))
        )
        origin = (
            f"{p['jewish_origin_main']} {p['jewish_origin_main_pct']:.0f}% of Jews "
            f"(CBS 2008 census, continent of origin): {shares}"
        )
    if not _blank(p.get("jew_born_abroad_pct")) and not _blank(p.get("jew_aliya_to1960_pct")):
        aliya = (
            f"{p['jew_born_abroad_pct']:.0f}% of Jews born abroad; of those, arrived to 1960 "
            f"{p['jew_aliya_to1960_pct']:.0f}% · 1961-89 {p.get('jew_aliya_1961_1989_pct', 0):.0f}% · "
            f"1990-2001 {p.get('jew_aliya_1990_2001_pct', 0):.0f}% · 2002+ {p.get('jew_aliya_2002plus_pct', 0):.0f}%"
        )
    arab_residents = ""
    if not _blank(p.get("arab_share")):
        arab_residents = f"{p['arab_share']:.0f}% of residents ({int(p.get('arab_pop') or 0):,} people)"
    median_age = "" if _blank(p.get("median_age")) else f"{p['median_age']:.0f} (Census 2022)"
    academic = (
        ""
        if _blank(p.get("academic_degree_pct"))
        else f"{p['academic_degree_pct']:.0f}% of adults (Census 2022)"
    )
    values = (
        kind,
        p.get("region"),
        founded,
        p.get("era"),
        year_source,
        founding_period,
        p.get("founded_by"),
        population,
        p.get("local_authority"),
        socio,
        p.get("movement"),
        p.get("religion"),
        community,
        mosques,
        arab_residents,
        median_age,
        academic,
        industry,
        origin,
        aliya,
        p.get("outline"),
    )
    lines = {"tt_names": " · ".join(n for n in (p.get("name_he"), p.get("name_ar")) if n)}
    for i, (label, value) in enumerate(zip(TOOLTIP_ROWS, values, strict=True), start=1):
        lines[f"tt_{i}"] = "" if _blank(value) else f"{label}: {value}"
    return lines


def subset(collection: dict, keep: pd.Series, colour_by: str = "era") -> dict:
    """The features that pass `keep`, each with `fill` set for the chosen colouring."""
    features = []
    for feature, ok in zip(collection["features"], keep.tolist(), strict=True):
        if not ok:
            continue
        props = dict(feature["properties"])
        if colour_by == "socio":
            props["fill"] = socio_colour(props.get("socio_cluster"))
        elif colour_by == "community":
            props["fill"] = community_colour(props.get("community"))
        elif colour_by == "arab":
            props["fill"] = arab_colour(props.get("arab_share"))
        elif colour_by == "industry":
            props["fill"] = industry_colour(props.get("industry_main_code"))
        elif colour_by == "origin":
            props["fill"] = origin_colour(props.get("jewish_origin_main"))
        elif colour_by == "period":
            props["fill"] = period_colour(props.get("founding_period"))
        elif colour_by == "mosques":
            props["fill"] = mosque_colour(props.get("mosques"))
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


def community_table(df: pd.DataFrame) -> pd.DataFrame:
    """Places and people per community, in COMMUNITIES order, then places with no open data.

    `population` is the headline population; `arab_pop` is CBS's count of Arab residents
    (only where CBS gives one). Counts are of the rows passed in, so filters apply.
    """
    label = df["community"].replace("", NO_COMMUNITY) if "community" in df.columns else None
    if label is None:
        return pd.DataFrame(columns=["community", "places", "population", "arab_pop"])
    pop = pd.to_numeric(df["population"], errors="coerce")
    grouped = (
        pd.DataFrame({"community": label, "population": pop, "arab_pop": df["arab_pop"]})
        .groupby("community")
        .agg(places=("community", "size"), population=("population", "sum"), arab_pop=("arab_pop", "sum"))
    )
    order = [*COMMUNITIES, NO_COMMUNITY]
    out = grouped.reindex([c for c in order if c in grouped.index]).reset_index()
    return out.astype({"places": int, "population": int, "arab_pop": int})


def arab_stats(df: pd.DataFrame) -> dict:
    """Headline numbers for the Arab localities among `df` (CBS localities file)."""
    has = df["arab_share"].notna()
    arab_pop = int(df.loc[has, "arab_pop"].sum())
    residents = int(df.loc[has, "arab_pop"].sum() + df.loc[has, "jewish_other_pop"].sum())
    return {
        "with_share": int(has.sum()),
        "arab_majority": int((df["arab_share"] >= 50).sum()),
        "arab_pop": arab_pop,
        "arab_share_of_residents": round(100 * arab_pop / residents, 1) if residents else None,
    }


def industry_counts(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    """(label, hex, places) per section present in `df`, largest first, then no data."""
    codes = df["industry_main_code"].replace("", NO_INDUSTRY).value_counts()
    rows = [
        (f"{c} · {INDUSTRY_SHORT[c]}", INDUSTRY_COLOURS[c], int(codes[c]))
        for c in codes.index
        if c in INDUSTRY_COLOURS
    ]
    return rows + [("No data", NO_DATA, int(codes.get(NO_INDUSTRY, 0)))]


def origin_counts(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    """(label, hex, places) per origin group (fixed order), then no data."""
    counts = df["jewish_origin_main"].replace("", NO_ORIGIN).value_counts()
    rows = [(g, ORIGIN_COLOURS[g], int(counts.get(g, 0))) for g in ORIGIN_COLOURS]
    return rows + [("No data", NO_DATA, int(counts.get(NO_ORIGIN, 0)))]


def period_counts(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    """(label, hex, places) per founding period, oldest first, then no data."""
    counts = df["founding_period"].replace("", NO_PERIOD).value_counts()
    rows = [
        (PERIOD_LABELS.get(p, p), PERIOD_RAMP[i], int(counts.get(p, 0))) for i, p in enumerate(PERIODS)
    ]
    return rows + [("No data", NO_DATA, int(counts.get(NO_PERIOD, 0)))]


def mosque_counts(df: pd.DataFrame) -> list[tuple[str, str, int]]:
    """(label, hex, places) per mosque bin, then places with none listed."""
    bins = df["mosques"].map(mosque_bin)
    rows = [(label, MOSQUE_RAMP[i], int((bins == i).sum())) for i, (label, _, _) in enumerate(MOSQUE_BINS)]
    return rows + [("None listed", NO_DATA, int(bins.isna().sum()))]
