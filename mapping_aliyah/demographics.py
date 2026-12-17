"""Community and demographic fields for localities. Pure functions, no network.

Everything here comes from a cited open source; nothing is guessed. What the open data
does NOT hold (hamula/clan membership, ethnic shares inside a town) is left blank.

Sources (also written into the GeoJSON under "sources"):
  cbs_localities  CBS localities file 2023, data.gov.il: Jews-and-others / Arabs / foreigners
                  population per locality ("provisional").
  census_2022     CBS Census 2022 "selected data by locality", data.gov.il: the religion group
                  of the locality and age, education and work figures.
  wikipedia       Wikipedia (CC BY-SA 4.0): the "Bedouin localities in Israel" category and the
                  two Circassian towns, matched through each page's Wikidata item.
"""

from __future__ import annotations

import re

SOURCES = {
    "cbs_localities": {
        "name": "CBS localities file 2023 (provisional): Arabs, Jews and others, foreigners",
        "url": "https://data.gov.il/dataset/localities-in-israel",
        "licence": "Israel open data licence (data.gov.il, 'other-open')",
    },
    "census_2022": {
        "name": "CBS Census 2022, selected data by locality: religion group, age, education, work",
        "url": "https://data.gov.il/dataset/2022",
        "licence": "Israel open data licence (data.gov.il, 'other-open')",
    },
    "wikipedia_bedouin": {
        "name": "Wikipedia, Category: Bedouin localities in Israel",
        "url": "https://en.wikipedia.org/wiki/Category:Bedouin_localities_in_Israel",
        "licence": "CC BY-SA 4.0",
    },
    "wikipedia_circassian": {
        "name": "Wikipedia: Kfar Kama and Rehaniya, 'the only two Circassian towns in Israel'",
        "url": "https://en.wikipedia.org/wiki/Rehaniya",
        "licence": "CC BY-SA 4.0",
    },
}

# Wikidata item -> (community, source key). Both Wikipedia articles say these are the only
# two Circassian towns in Israel.
CIRCASSIAN = {"Q2576600": "Kfar Kama", "Q2916856": "Rehaniya"}

CENSUS_RELIGION = {
    1: "Jewish",
    2: "Muslim",
    3: "Christian",
    5: "Druze",
    6: "Other religion",
}

# The community labels the app filters on, in display order.
COMMUNITIES = (
    "Jewish",
    "Muslim Arab",
    "Christian Arab",
    "Druze",
    "Bedouin",
    "Circassian",
    "Other or mixed",
)

# Census 2022 column -> (property, kind). Values come as numbers or strings like "1,234".
CENSUS_FIELDS = {
    "age_median": ("median_age", float),
    "age0_19_pcnt": ("age_under_20_pct", float),
    "age65_pcnt": ("age_65_plus_pct", float),
    "AcadmCert_pcnt": ("academic_degree_pct", float),
    "WrkY_pcnt": ("worked_last_year_pct", float),
    "size_avg": ("household_size", float),
}


def number(value) -> float | None:
    """A number out of CBS's mixed cells: 12, "12.5", "8,657", "..", None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    text = re.sub(r"[,\s%]", "", str(value))
    try:
        return float(text)
    except ValueError:
        return None


def cbs_population_groups(records: list[dict]) -> dict[str, dict]:
    """CBS locality code -> Arab / Jewish-and-other / foreign population and Arab share."""
    out = {}
    for r in records:
        code = r.get("סמל יישוב")
        if code is None:
            continue
        arabs = number(r.get("ערבים - ארעי"))
        jews = number(r.get("יהודים ואחרים - ארעי"))
        foreign = number(r.get("זרים - ארעי"))
        if arabs is None and jews is None and foreign is None:
            continue
        arabs, jews, foreign = (int(x or 0) for x in (arabs, jews, foreign))
        residents = arabs + jews  # shares are of Israeli residents; foreigners are shown apart
        out[str(int(code))] = {
            "arab_pop": arabs,
            "jewish_other_pop": jews,
            "foreign_pop": foreign,
            "arab_share": round(100 * arabs / residents, 1) if residents else None,
        }
    return out


def census_rows(records: list[dict]) -> dict[str, dict]:
    """CBS locality code -> census religion group and the figures above (locality rows only)."""
    out = {}
    for r in records:
        if r.get("StatArea") is not None or not r.get("LocalityCode"):
            continue
        row = {"census_religion": CENSUS_RELIGION.get(r.get("religion"))}
        for column, (prop, _kind) in CENSUS_FIELDS.items():
            value = number(r.get(column))
            if value is not None:
                row[prop] = value
        out[str(int(number(r["LocalityCode"])))] = row
    return out


def community_for(
    properties: dict,
    census_religion: str | None,
    wikidata_bedouin: set[str],
) -> tuple[str, str, str] | None:
    """(community, why, source key) for one place, or None when open data does not say.

    Order matters: a CBS Bedouin tribe or a Wikipedia Bedouin locality is Bedouin even though
    the census calls the people Muslim; the two Circassian towns come from Wikipedia; then the
    census religion group of the locality. Places the census calls Jewish but where Arabs are
    a large share stay "Jewish" with the Arab share shown beside it (mixed cities).
    """
    qid = properties.get("wikidata") or ""
    if properties.get("religion") == "Bedouin tribe":
        return "Bedouin", "CBS lists it as a Bedouin tribe", "cbs_localities"
    if qid in CIRCASSIAN:
        return "Circassian", "Wikipedia: one of two Circassian towns in Israel", "wikipedia_circassian"
    if qid and qid in wikidata_bedouin:
        return "Bedouin", "Wikipedia category: Bedouin localities in Israel", "wikipedia_bedouin"
    if census_religion == "Muslim":
        return "Muslim Arab", "Census 2022: majority-Muslim locality", "census_2022"
    if census_religion == "Christian":
        return "Christian Arab", "Census 2022: majority-Christian locality", "census_2022"
    if census_religion == "Druze":
        return "Druze", "Census 2022: majority-Druze locality", "census_2022"
    if census_religion == "Other religion":
        return "Other or mixed", "Census 2022: other religion", "census_2022"
    if census_religion == "Jewish":
        return "Jewish", "Census 2022: majority-Jewish locality", "census_2022"
    if properties.get("religion") == "Jewish":
        return "Jewish", "CBS locality religion: Jewish", "cbs_localities"
    if properties.get("religion") == "Mixed":
        return "Other or mixed", "CBS locality religion: mixed", "cbs_localities"
    return None


def enrich(
    collection: dict,
    groups: dict[str, dict],
    census: dict[str, dict],
    wikidata_bedouin: set[str],
) -> dict[str, int]:
    """Add the fields to every feature in place; return coverage counts."""
    counts = {
        "places": 0,
        "population_groups": 0,
        "community": 0,
        "census": 0,
        "bedouin_from_wikipedia": 0,
    }
    for f in collection["features"]:
        p = f["properties"]
        counts["places"] += 1
        key = str(p.get("key", ""))
        code = key.removeprefix("cbs-") if key.startswith("cbs-") else None
        census_row = census.get(code) if code else None
        if code and code in groups:
            p.update(groups[code])
            p["groups_source"] = "CBS localities 2023 (provisional)"
            counts["population_groups"] += 1
        if census_row:
            p.update({k: v for k, v in census_row.items() if v is not None})
            p["census_source"] = "CBS Census 2022"
            counts["census"] += 1
        found = community_for(p, (census_row or {}).get("census_religion"), wikidata_bedouin)
        if found:
            p["community"], p["community_basis"], source = found
            p["community_url"] = SOURCES[source]["url"]
            counts["community"] += 1
            if source == "wikipedia_bedouin":
                counts["bedouin_from_wikipedia"] += 1
    collection.setdefault("sources", {}).update(SOURCES)
    return counts
