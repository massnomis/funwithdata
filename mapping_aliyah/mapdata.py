"""Load the built GeoJSON and slice it for the app. No Streamlit here."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
from eras import ERAS, UNDATED, rgb

DATA = Path(__file__).resolve().parent / "data" / "localities.geojson.gz"

# The slider's floor. Anything founded earlier counts as this year.
FIRST_YEAR = 1800

# Socioeconomic cluster 1 (lowest) .. 10 (highest), one blue ramp light -> dark.
SOCIO_RAMP = (
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
)
NO_DATA = UNDATED.hex


def load(path: Path = DATA) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def frame(collection: dict) -> pd.DataFrame:
    """One row per locality: the feature properties, in feature order."""
    df = pd.DataFrame([f["properties"] for f in collection["features"]])
    df["founded"] = df["founded"].astype("Int64")
    df["population"] = df["population"].astype("Int64")
    df["socio_cluster"] = df["socio_cluster"].astype("Int64")
    return df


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


def socio_colour(cluster) -> list[int]:
    if cluster is None or pd.isna(cluster) or not 1 <= int(cluster) <= 10:
        return rgb(NO_DATA)
    return rgb(SOCIO_RAMP[int(cluster) - 1])


# Hover card row labels, in display order.
TOOLTIP_ROWS = (
    "Founded",
    "Era",
    "Kind",
    "Movement",
    "Founded by",
    "Religion",
    "Population",
    "Socioeconomic cluster",
    "Area",
    "Outline",
)


def _blank(value) -> bool:
    return value is None or value == "" or (isinstance(value, float) and pd.isna(value))


def tooltip_lines(p: dict) -> dict[str, str]:
    """Plain-text hover card lines: tt_names, then tt_1.. in TOOLTIP_ROWS order.

    The map escapes what it substitutes, so these are text, not HTML. A row
    with nothing to say is an empty string and takes no space.
    """
    founded = p.get("founded_text") or ""
    if p.get("year_source"):
        founded += f" ({p['year_source']})"
    population = p.get("population")
    if not _blank(population):
        population = f"{int(population):,}"
        if p.get("population_source"):
            population += f" ({p['population_source']})"
    socio = p.get("socio_cluster")
    if not _blank(socio):
        socio = f"{int(socio)} of 10 ({p.get('socio_source', '')})"
    values = (
        founded,
        p.get("era"),
        p.get("type"),
        p.get("movement"),
        p.get("founded_by"),
        p.get("religion"),
        population,
        socio,
        p.get("region"),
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
        props["fill"] = (
            socio_colour(props.get("socio_cluster")) if colour_by == "socio" else props["colour"]
        )
        features.append({**feature, "properties": props})
    return {"type": "FeatureCollection", "features": features}


def era_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Localities per era, in era order, with each era's colour."""
    counts = df["era"].value_counts()
    rows = [
        {"era": era.label, "hex": era.hex, "count": int(counts.get(era.label, 0))}
        for era in (*ERAS, UNDATED)
    ]
    return pd.DataFrame(rows)
