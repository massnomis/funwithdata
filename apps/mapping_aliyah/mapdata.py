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


def load(path: Path = DATA) -> dict:
    """The localities layer: the shared geo server, else geo.sqlite, else the file.

    Core towns are shadow-compared only (ZIONDATA_TOWNS_SOURCE=shadow|core):
    the 1,708 localities carry founding years, population and outlines core
    does not have, and no osm_id join key, so the file is always what is
    served here. See shared/towns.py.
    """
    if geo_client is not None and path == DATA:
        collection = geo_client.layer(
            "mapping_aliyah_localities", fallback=lambda: _read(path), source=path
        )
    else:
        collection = _read(path)
    if towns is not None and path == DATA:
        towns.mapping_shadow(collection)  # logs the diff; never raises, never serves
    return collection


def frame(collection: dict) -> pd.DataFrame:
    """One row per locality: the feature properties, in feature order."""
    df = pd.DataFrame([f["properties"] for f in collection["features"]])
    df["founded"] = df["founded"].astype("Int64")
    df["population"] = df["population"].astype("Int64")
    df["socio_cluster"] = df["socio_cluster"].astype("Int64")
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
            socio_colour(props.get("socio_cluster"))
            if colour_by == "socio"
            else ERA_FILL.get(props.get("era"), props["colour"])
        )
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
