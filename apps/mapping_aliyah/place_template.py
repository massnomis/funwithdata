"""Fixed place template for Mapping Aliyah.

Every place card shows the same non-sensitive rows: value, year, source,
Israel benchmark and peer context (district median, similar-size median).
Blank is always "not published", never zero; small cells carry an explicit
suppression label. Sensitive aggregates are never part of this template.

Pure functions only: no Streamlit, no network, no new data.
"""

from __future__ import annotations

import pandas as pd

CHECKED_DATE = "28 December 2026"

# Ordered, non-sensitive only (no religion/origin/aliyah/safety).
MEASURE_META: dict[str, dict[str, str]] = {
    "age_median": {
        "en": "Median age",
        "he": "גיל חציוני",
        "year": "2022",
        "unit": "years",
        "source": "CBS Census 2022",
        "col": "age_median",
        "kind": "years",
        "how": "Median age of residents on the census day, 2 April 2022, from the "
        "Central Bureau of Statistics census tally for the locality.",
    },
    "household_size": {
        "en": "Average household size",
        "he": "גודל משק בית ממוצע",
        "year": "2022",
        "unit": "people",
        "source": "CBS Census 2022",
        "col": "household_size_avg",
        "kind": "people",
        "how": "Residents divided by households counted on the census day, 2 April 2022 "
        "(CBS Census 2022).",
    },
    "degree": {
        "en": "Academic degree, age 15+",
        "he": "תואר אקדמי, גיל 15+",
        "year": "2022",
        "unit": "%",
        "source": "CBS Census 2022",
        "col": "academic_degree_pcnt",
        "kind": "pcnt",
        "how": "Share of residents aged 15 and over whose highest qualification is an "
        "academic degree, census day 2022 (CBS).",
    },
    "wage": {
        "en": "Median employee wage",
        "he": "שכר חציוני לשכיר",
        "year": "2022",
        "unit": "₪ a year",
        "source": "CBS Census 2022",
        "col": "employee_median_annual_wage",
        "kind": "wage",
        "how": "Median gross annual wage of employees aged 15+ who worked in the past "
        "year, census day 2022 (CBS).",
    },
    "own": {
        "en": "Households who own their home",
        "he": "משקי בית בעלי דירה",
        "year": "2022",
        "unit": "%",
        "source": "CBS Census 2022",
        "col": "own_home_pcnt",
        "kind": "pcnt",
        "how": "Share of households living in a home they own, census day 2022 (CBS).",
    },
    "pop_growth_2024": {
        "en": "Population growth 2023–2024",
        "he": "גידול אוכלוסייה 2023–2024",
        "year": "2024",
        "unit": "%",
        "source": "CBS end-of-year population estimate",
        "col": "pop_growth_2023_2024_pcnt",
        "kind": "pcnt",
        "how": "Change in residents between the end-2023 and end-2024 CBS population "
        "estimates, as a share of end-2023.",
    },
    "elevation": {
        "en": "Average elevation",
        "he": "גובה ממוצע",
        "year": "2025",
        "unit": "metres",
        "source": "CBS localities file (updated 2025)",
        "col": "elevation_m",
        "kind": "metres",
        "how": "Average elevation above sea level recorded for the locality in the CBS "
        "localities file (updated 2025).",
    },
    "arnona_avg": {
        "en": "Average residential arnona charged",
        "he": "ארנונה ממוצעת למגורים",
        "year": "2025",
        "unit": "₪/m²",
        "source": "Local-authority arnona data 2025 (authority/council level)",
        "col": "arnona_avg_2025_ils_m2",
        "kind": "ils_m2",
        "how": "Average residential arnona charged per m² in 2025. It is an "
        "authority/council-level figure: regional-council towns share their council's "
        "figure.",
    },
}

SMALL_PLACE_POP = 2000
MIN_PEERS = 5


def _blank(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return value == ""


def _fmt(value, kind: str) -> str:
    if _blank(value):
        return "—"
    v = float(value)
    if kind == "pcnt":
        return f"{v:.1f}%"
    if kind == "years":
        return f"{v:.1f}"
    if kind == "people":
        return f"{v:.1f}"
    if kind == "wage":
        return f"₪{v:,.0f}"
    if kind == "metres":
        return f"{v:,.0f} m"
    if kind == "ils_m2":
        return f"₪{v:,.1f}/m²"
    return f"{v:,.1f}"


def suppression_label(row: dict, col: str) -> str:
    """Plain-text reason a cell is blank — never zero, never guessed."""
    pop = row.get("population")
    small = not _blank(pop) and float(pop) < SMALL_PLACE_POP
    base = "Not published for this place (blank, never zero)"
    if col == "olim_arrivals_2025":
        base = "Suppressed by source: fewer than 5 in this cell (never zero)"
    if small:
        base += "; small place under 2,000 residents — not ranked"
    return base


def _peers(df: pd.DataFrame, row: dict, col: str) -> tuple[float | None, float | None, int, int]:
    """(district median, similar-size median, n district, n similar).

    Similar-size = the nearest places by population (excluding this one),
    so a village is compared with villages, not with cities. A median is
    withheld when fewer than MIN_PEERS peers have a published figure.
    """
    if col not in df.columns:
        return None, None, 0, 0
    key = str(row.get("key"))
    values = pd.to_numeric(df[col], errors="coerce")
    district = row.get("district")
    dist_vals = pd.Series(dtype=float)
    if not _blank(district) and "district" in df.columns:
        dist_mask = (df["district"] == district) & (df["key"].astype(str) != key)
        dist_vals = values[dist_mask].dropna()
    sim_vals = pd.Series(dtype=float)
    if "population" in df.columns and not _blank(row.get("population")):
        pop = pd.to_numeric(df["population"], errors="coerce")
        others = df[df["key"].astype(str) != key].copy()
        others["_v"] = values[others.index]
        others["_d"] = (pop[others.index] - float(row["population"])).abs()
        others = others.dropna(subset=["_v"]).sort_values("_d").head(15)
        sim_vals = others["_v"].astype(float)
    dist_med = float(dist_vals.median()) if len(dist_vals) >= MIN_PEERS else None
    sim_med = float(sim_vals.median()) if len(sim_vals) >= MIN_PEERS else None
    return dist_med, sim_med, int(len(dist_vals)), int(len(sim_vals))


def place_profile(df: pd.DataFrame, row: dict, national: dict | None = None) -> list[dict]:
    """One fixed row per non-sensitive measure, with source, year and context."""
    rows: list[dict] = []
    for key, meta in MEASURE_META.items():
        col = meta["col"]
        value = row.get(col)
        israel = (national or {}).get(col)
        dist_med, sim_med, dist_n, sim_n = _peers(df, row, col)
        blank = _blank(value)
        rows.append(
            {
                "key": key,
                "label_en": meta["en"],
                "label_he": meta["he"],
                "value": "—" if blank else _fmt(value, meta["kind"]),
                "year": meta["year"],
                "unit": meta["unit"],
                "source": meta["source"],
                "israel": _fmt(israel, meta["kind"]),
                "district_median": _fmt(dist_med, meta["kind"]) if dist_med is not None else "—",
                "similar_size_median": _fmt(sim_med, meta["kind"])
                if sim_med is not None
                else "—",
                "district_peers": dist_n,
                "similar_peers": sim_n,
                "suppression": suppression_label(row, col) if blank else "",
            }
        )
    return rows


def how_counted(key: str) -> str:
    meta = MEASURE_META.get(key)
    if not meta:
        return "How this figure is counted is described in the data catalogue below."
    return f"{meta['how']} Source: {meta['source']} · Year: {meta['year']}."


NEXT_STEPS: tuple[dict[str, str], ...] = (
    {
        "en": "Ministry of Aliyah and Integration — official absorption information",
        "he": "משרד העלייה והקליטה — מידע רשמי על קליטה",
        "url": "https://www.gov.il/he/departments/ministry_of_aliyah_and_integration",
    },
    {
        "en": "Nefesh B'Nefesh — aliyah guidance (North America/UK)",
        "he": "נפש בנפש — ליווי עלייה",
        "url": "https://www.nbn.org.il/",
    },
    {
        "en": "The Jewish Agency for Israel — aliyah and absorption",
        "he": "הסוכנות היהודית — עלייה וקליטה",
        "url": "https://www.jewishagency.org/aliyah/",
    },
)


def next_steps() -> list[dict[str, str]]:
    return [{**step, "checked": CHECKED_DATE} for step in NEXT_STEPS]


def trust_strip(n_places: int, data_date: str) -> str:
    return (
        "Source: Mapping Aliyah held localities file (CBS localities, CBS Census 2022 and "
        f"the datasets named in the data catalogue) - Page data built: {data_date}; each figure's year is shown - "
        f"Coverage: {n_places:,} places held - Caveat: a dash means not published for "
        "this place, never zero; peer medians are withheld under 5 peers; sensitive "
        "aggregates are never coloured or ranked."
    )


def autocomplete_labels(df: pd.DataFrame) -> dict[str, str]:
    """HE+EN labels for the held place index, keyed by locality key."""
    labels: dict[str, str] = {}
    for _, r in df.sort_values(["name", "region", "key"]).iterrows():
        parts = [str(r["name"])]
        if not _blank(r.get("name_he")):
            parts.append(str(r["name_he"]))
        if not _blank(r.get("name_ar")):
            parts.append(str(r["name_ar"]))
        label = " · ".join(parts)
        if not _blank(r.get("region")):
            label += f" ({r['region']})"
        labels[str(r["key"])] = label
    return labels
