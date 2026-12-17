"""Industry, founding period and mosque fields from over.org.il's public tables. Pure functions.

over.org.il republishes open data; it shows no licence of its own, so each source below names the
publisher the table says it came from. Nothing is guessed: a place with no row gets no field.

  industry   CBS "Localities layer 2008 - employment branches" (2008 census): per cent of
             employed persons by industry. Table append_cbs_pub_file_61a694e3_ecc7e542.
  founding   Atlas of Israel (atlas.gov.il) layer 238012, "development of localities". Table
             idx.govmap_238012_d1f5203b_2277cdde. `estab_fixed` is the founding period in reading
             order ("1948 - 1967"); `estab_period` is the same range with the two years swapped
             ("1967 - 1948", a right-to-left display artefact), so only `estab_fixed` is used.
  origin     CBS "Localities layer 2008 - origin" (2008 census): per cent of the locality's JEWS by
             country-of-birth group, aliya period and continent of origin. Table
             append_cbs_pub_file_09224da6_b27e9501 (dataset b27e9501-c6e1-4372-a2da-31e9fac4b041).
  mosques    Ministry of Interior "list of mosques" on data.gov.il (interior_affairs/misgadim),
             one row per mosque with the locality's Hebrew name. Table append_misgadim_1bc603ff.
"""

from __future__ import annotations

import re
from collections import Counter

SOURCES = {
    "over_industry_2008": {
        "name": "CBS localities layer 2008, employment branches (2008 census), via over.org.il",
        "url": "https://www.over.org.il/api/append/ecc7e542-eb7f-408d-a590-0aa3fb5442d2/rows",
        "publisher": "Central Bureau of Statistics (cbs.gov.il), file Setl2008_Industries.zip",
        "licence": "none shown by over.org.il; CBS publication",
    },
    "cbs_industry_legend_2008": {
        "name": "CBS Setl2008_Industries_attribute_table.xls (sheet Industries_Layer): descriptions of IndstA_pcnt to IndstO_pcnt",
        "url": "https://www.cbs.gov.il/he/publications/DocLib/2022/קטלוג/1. יישובים וחלוקות גאוגרפיות/Setl2008_Industries.zip",
        "publisher": "Central Bureau of Statistics (cbs.gov.il)",
        "licence": "CBS publication",
    },
    "over_origin_2008": {
        "name": "CBS localities layer 2008, origin of Jews (2008 census), via over.org.il",
        "url": "https://www.over.org.il/api/tables/append_cbs_pub_file_09224da6_b27e9501/detail",
        "publisher": "Central Bureau of Statistics (cbs.gov.il), file Setl2008_Origin.zip",
        "licence": "none shown by over.org.il; CBS publication",
    },
    "cbs_origin_legend_2008": {
        "name": "CBS Setl2008_Origin attribute table (sheet Origin_Layer): descriptions of j_isr_pcnt to america_pcnt",
        "url": "https://www.cbs.gov.il/he/publications/DocLib/2022/קטלוג/1. יישובים וחלוקות גאוגרפיות/Setl2008_Origin.zip",
        "publisher": "Central Bureau of Statistics (cbs.gov.il)",
        "licence": "CBS publication",
    },
    "over_founding_period": {
        "name": "Atlas of Israel, development of localities (layer 238012), via over.org.il",
        "url": "https://www.over.org.il/api/tables/govmap_238012_d1f5203b_2277cdde/features",
        "publisher": "atlas.gov.il (https://www.atlas.gov.il/?lay=238012)",
        "licence": "none shown by over.org.il; Atlas of Israel layer",
    },
    "over_mosques": {
        "name": "Ministry of Interior list of mosques, via over.org.il",
        "url": "https://www.over.org.il/api/append/1bc603ff-a543-472e-90f9-d3a867782b84/rows",
        "publisher": "data.gov.il, interior_affairs/misgadim",
        "licence": "none shown by over.org.il; data.gov.il listing",
    },
}

# Section letters of the 2008 file, A to O (X is "unknown" and has no label). The legend is CBS's own
# Setl2008_Industries_attribute_table.xls (sheet Industries_Layer), the attribute table shipped inside
# Setl2008_Industries.zip, which over.org.il's copy of the table lacked. It is CBS's 2008 grouping,
# not ISIC rev.4. Hebrew wording is CBS's; the English is a concise translation.
SECTIONS = "ABCDEFGHIJKLMNO"
INDUSTRY_LABELS: dict[str, tuple[str, str]] = {
    "A": ("חקלאות", "Agriculture"),
    "B": ("תעשייה (כרייה וחרושת)", "Industry (mining and manufacturing)"),
    "C": ("חשמל ומים", "Electricity and water"),
    "D": ("בינוי (בנייה ועבודות הנדסה אזרחית)", "Construction (building and civil engineering)"),
    "E": (
        "מסחר סיטונאי וקמעונאי, תיקון כלי רכב מנועיים, אופנועים, קטנועים וטובין לשימוש אישי וביתי",
        "Wholesale and retail trade; repair of motor vehicles, motorcycles and personal/household goods",
    ),
    "F": ("שירותי אירוח ואוכל", "Accommodation and food services"),
    "G": ("תחבורה, אחסנה ותקשורת", "Transport, storage and communications"),
    "H": ("בנקאות, ביטוח ומוסדות פיננסיים אחרים", "Banking, insurance and other financial institutions"),
    "I": ("נכסי דלא ניידי, פעילויות השכרה ושירותים עסקיים", "Real estate, rental and business services"),
    "J": ("מינהל ציבורי", "Public administration"),
    "K": ("חינוך", "Education"),
    "L": ("שירותי בריאות ושירותי רווחה וסעד", "Health, welfare and social services"),
    "M": ("שירותים קהילתיים, חברתיים, אישיים ואחרים", "Community, social, personal and other services"),
    "N": ("שירותים למשק הבית על-ידי פרטיים", "Services to households by private persons"),
    "O": ("ארגונים וגופים חוץ מדינתיים", "Organizations and bodies outside the state"),
}
INDUSTRY_YEAR = "2008 census"

# Origin layer (2008 census), all per cent of the locality's Jews. Source column -> app field.
# Origin = continent of origin (father's birthplace; Israel = origin Israel, i.e. Israeli-born
# father), not birthplace; the census groups are only a rough Mizrahi/Ashkenazi proxy.
ORIGIN_FIELDS = {
    "j_isr_pcnt": "jew_born_israel_pct",
    "j_abr_pcnt": "jew_born_abroad_pct",
    "israel_pcnt": "jew_origin_israel_pct",
    "asia_pcnt": "jew_origin_asia_pct",
    "africa_pcnt": "jew_origin_africa_pct",
    "europe_pcnt": "jew_origin_europe_pct",
    "america_pcnt": "jew_origin_america_pct",
    "aliya1960_pcnt": "jew_aliya_to1960_pct",
    "aliya61_89_pcnt": "jew_aliya_1961_1989_pct",
    "aliya90_01_pcnt": "jew_aliya_1990_2001_pct",
    "aliya2002_pcnt": "jew_aliya_2002plus_pct",
}
# Order is the tie-break: the five origin groups, as (field, label shown in the app).
ORIGIN_GROUPS = (
    ("jew_origin_israel_pct", "Israel"),
    ("jew_origin_asia_pct", "Asia"),
    ("jew_origin_africa_pct", "Africa"),
    ("jew_origin_europe_pct", "Europe"),
    ("jew_origin_america_pct", "America & Oceania"),
)

# Mosque list names that differ from the app's Hebrew name for the same place. Each pair was
# checked by hand against the CBS locality code; nothing is matched by similarity at run time.
MOSQUE_ALIASES = {
    "אום אלפחם": "2710",
    "אום אלקטף": "2024",
    "אלסיד": "1359",
    "אלעוריאן": "1316",
    "דיר אלאסד": "490",
    "דיר חנא": "492",
    "דמידה": "1317",
    "חוסינייה": "1332",
    "סחנין": "7500",
    "עוספיא": "534",
    "עילבון": "530",
    "ערערה בנגב": "1192",
    "פרדיס": "537",
    "שגב שלום": "1286",
    "גיסר אלזרקא": "541",
    "גלגוליה": "627",
    "מגד כרום": "516",
    "דבוריה": "489",
    "זראזיר": "975",
    "רייחניה": "540",
    "עין ראפא": "514",
    "גוש חלב": "487",
    "רמאנה": "539",
    "אלחואלד": "1321",
    "ביר אלמאסור": "998",
    "טובא": "962",
    "תרשיחא": "1063",
    # one CBS locality made of several villages the mosque list names separately
    "כעבייה": "978",
    "טבאש": "978",
    "חג'אג'רה": "978",
    "גדידה": "1292",
    "מכר": "1292",
}


def _pct(value) -> float | None:
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if number > 0 else None


def industry_rows(records: list[dict], labels: dict | None = None) -> dict[str, dict]:
    """CBS locality code -> main (and second) industry among sections A to O.

    The X "other or unknown" share and blank cells are ignored. Ties go to the earlier section
    letter, so the result never depends on row order. Duplicate rows for one code are merged
    by keeping the first. A locality with no A to O figure is left out.
    """
    labels = INDUSTRY_LABELS if labels is None else labels
    out: dict[str, dict] = {}
    for r in records:
        code = str(r.get("LocalityCode") or "").strip()
        if not code.isdigit() or str(int(code)) in out:
            continue
        shares = [(letter, _pct(r.get(f"Indst{letter}_pcnt"))) for letter in SECTIONS]
        ranked = sorted(((l, v) for l, v in shares if v is not None), key=lambda lv: (-lv[1], lv[0]))
        if not ranked:
            continue
        row = {"industry_main_code": ranked[0][0], "industry_main_pct": ranked[0][1]}
        if ranked[0][0] in labels:
            row["industry_main"], row["industry_main_en"] = labels[ranked[0][0]]
        if len(ranked) > 1:
            row["industry_second_code"] = ranked[1][0]
            row["industry_second_pct"] = ranked[1][1]
            if ranked[1][0] in labels:
                row["industry_second"] = labels[ranked[1][0]][0]
        out[str(int(code))] = row
    return out


def _pct0(value) -> float | None:
    """Like _pct but keeps a real 0 (a 0% origin share is a figure, not a blank)."""
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if number >= 0 else None


def origin_rows(records: list[dict]) -> dict[str, dict]:
    """CBS locality code -> origin-of-Jews shares plus the largest of the five origin groups.

    Blank cells stay missing. `jewish_origin_main` is the group with the largest share; ties go
    to the earlier group in ORIGIN_GROUPS. It is only set when at least one origin share is
    greater than 0. Duplicate rows for one code keep the first. A row with no figure at all is
    left out.
    """
    out: dict[str, dict] = {}
    for r in records:
        code = str(r.get("LocalityCode") or "").strip()
        if not code.isdigit() or str(int(code)) in out:
            continue
        row = {}
        for src, field in ORIGIN_FIELDS.items():
            v = _pct0(r.get(src))
            if v is not None:
                row[field] = v
        if not row:
            continue
        ranked = sorted(
            ((label, row[f]) for f, label in ORIGIN_GROUPS if f in row and row[f] > 0),
            key=lambda lv: -lv[1],
        )
        if ranked:
            row["jewish_origin_main"], row["jewish_origin_main_pct"] = ranked[0]
        out[str(int(code))] = row
    return out


def founding_periods(features: list[dict]) -> dict[str, str]:
    """CBS locality code -> founding period such as "1948 - 1967" or "עד 1919".

    Uses `estab_fixed`. "אין מידע" (no information) and blanks give no period.
    """
    out: dict[str, str] = {}
    for f in features:
        p = f.get("properties", f)
        code = str(p.get("value3") or "").strip()
        period = re.sub(r"\s+", " ", str(p.get("estab_fixed") or "")).strip()
        if code.isdigit() and period and period != "אין מידע":
            out.setdefault(str(int(code)), period)
    return out


def _norm(name) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip()


def mosque_counts(records: list[dict], names: dict[str, str]) -> tuple[dict[str, int], list[str]]:
    """(CBS locality code -> number of mosques, mosque-list names left unmatched).

    `names` maps each Israeli locality's Hebrew name to its code, with names shared by two
    localities removed. A mosque counts once per (locality, mosque name) pair.
    """
    pairs = {(_norm(r.get("שם היישוב")), _norm(r.get("שם המסגד"))) for r in records}
    pairs = {p for p in pairs if p[0]}
    counts: Counter[str] = Counter()
    unmatched: set[str] = set()
    for place, _mosque in sorted(pairs):
        code = names.get(place) or MOSQUE_ALIASES.get(place)
        if code:
            counts[code] += 1
        else:
            unmatched.add(place)
    return dict(counts), sorted(unmatched)


def unique_names(collection: dict) -> dict[str, str]:
    """Hebrew name -> CBS code for Israeli (cbs-) localities whose name is not shared."""
    seen: dict[str, list[str]] = {}
    for f in collection["features"]:
        p = f["properties"]
        key = str(p.get("key", ""))
        if key.startswith("cbs-"):
            seen.setdefault(_norm(p.get("name_he")), []).append(key[4:])
    return {n: c[0] for n, c in seen.items() if n and len(c) == 1}


def enrich(
    collection: dict,
    industry: dict[str, dict],
    periods: dict[str, str],
    mosques: dict[str, int],
    origin: dict[str, dict] | None = None,
) -> dict[str, int]:
    """Add the fields to every Israeli (cbs-) feature in place; return coverage counts."""
    counts = {"places": 0, "industry": 0, "founding_period": 0, "mosques": 0, "origin": 0, "origin_main": 0}
    origin = origin or {}
    for f in collection["features"]:
        p = f["properties"]
        counts["places"] += 1
        key = str(p.get("key", ""))
        code = key[4:] if key.startswith("cbs-") else None
        if not code:
            continue
        if code in industry:
            p.update(industry[code])
            p["industry_source"] = f"CBS {INDUSTRY_YEAR} (via over.org.il)"
            counts["industry"] += 1
        if code in periods:
            p["founding_period"] = periods[code]
            p["founding_period_source"] = "Atlas of Israel (via over.org.il)"
            counts["founding_period"] += 1
        if code in origin:
            p.update(origin[code])
            p["origin_source"] = f"CBS {INDUSTRY_YEAR}, Jews only (via over.org.il)"
            counts["origin"] += 1
            counts["origin_main"] += "jewish_origin_main" in origin[code]
        if mosques.get(code):
            p["mosques"] = mosques[code]
            p["mosques_source"] = "Ministry of Interior mosque list (via over.org.il)"
            counts["mosques"] += 1
    collection.setdefault("sources", {}).update(SOURCES)
    return counts
