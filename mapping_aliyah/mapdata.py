"""Load the built GeoJSON and slice it for the app. No Streamlit here."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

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
) -> pd.Series:
    """Which rows survive the filters. Years before FIRST_YEAR count as FIRST_YEAR.

    `communities` keeps places with one of those labels; "No open data" selects places with
    none. `arab_share` is a (low, high) range in per cent and, unless it is the full 0 to 100,
    drops places with no recorded share.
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
    return keep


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
