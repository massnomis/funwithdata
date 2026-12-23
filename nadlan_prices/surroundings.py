"""What is around one address: shelters, airport noise, zoning plans and police cases.

Each function takes the lookup page's cached `fetch(path, params)` so every call stays on
the Streamlit server, is cached for a day, and can be faked in tests. All of it comes from
over.org.il's public GET endpoints:
- /api/tables/govmap_226453_b707be81_75be7c96/features  shelters (Survey of Israel map layer)
- /api/tables/govmap_417_bbd1243d_ece1cf3b/features     shelters (a second govmap layer)
- /api/tables/govmap_301_6b519171_91b518f8/features     airport noise contours (Ldn bands)
- /api/tables/append_mavat_landuse_eb1a4cf3_92bc707f/features  land use by plan (mavat)
- /api/append/{dataset}/datastore_search               Israel Police case files, one per year

Limits worth knowing, and shown on the page:
- the shelter layers carry a point and nothing else: no name, address or size;
- the only noise map is around airfields; there is no road or rail noise layer;
- the land use layer covers the plans mavat has drawn digitally, not every plan in force;
- police cases are placed in CBS 2011 statistical areas, and many cases only in a town.
"""

from __future__ import annotations

import json
import math

import pandas as pd
from shapely.geometry import Point, shape

SHELTER_LAYERS = (
    "/api/tables/govmap_226453_b707be81_75be7c96/features",
    "/api/tables/govmap_417_bbd1243d_ece1cf3b/features",
)
NOISE_LAYER = "/api/tables/govmap_301_6b519171_91b518f8/features"
ZONING_LAYER = "/api/tables/append_mavat_landuse_eb1a4cf3_92bc707f/features"
# One Israel Police dataset per year on over.org.il, newest first.
CRIME_DATASETS = {
    2025: "69a37f7d-b7c0-4563-9aaf-0e928322d0af",
    2024: "a7958e37-2086-4514-a302-48fc1e71d687",
}
SHELTER_RADIUS_M = 500
CRIME_PAGE = 500  # the datastore's largest page
CRIME_MAX_ROWS = 5000  # a statistical area rarely has more than a few hundred cases a year

# Offence groups seen in the police files. Any other group keeps its Hebrew name.
CRIME_GROUPS = {
    "100": "Security",
    "200": "Public order",
    "300": "Against a person",  # עבירות נגד אדם
    "400": "Against the body",  # עבירות נגד גוף
    "500": "Sexual",
    "600": "Morality",
    "700": "Property",
    "800": "Fraud",
    "900": "Economic",
    "1000": "Administrative",
    "1100": "Licensing",
    "1300": "Definition clauses",  # סעיפי הגדרה
    "10000": "Traffic",
    "-1": "Entry error",
}
PLAN_STATUS = {
    "אישור": "Approved",
    "הכרעה בהתנגדויות / אישור": "Objections decided",
    "בהליך אישור": "Being approved",
    "הפקדה להתנגדויות/השגות": "Open for objections",
    "במילוי תנאים להפקדה": "Before deposit",
    "בבדיקה תכנונית": "Under review",
    "בבדיקת תנאי סף": "First checks",
    "מסמך מדיניות": "Policy paper",
    "העברה לממשלה לאישור": "With the government",
    "תסקיר סביבתי": "Environmental review",
}
LAND_USE = {
    "מגורים": "Homes",
    "מגורים א'": "Homes A",
    "מגורים ב'": "Homes B",
    "מגורים ג'": "Homes C",
    "מגורים ד'": "Homes D",
    "מגורים ומסחר": "Homes and shops",
    "מגורים בישוב כפרי": "Village homes",
    "דרך מוצעת": "Planned road",
    "דרך מאושרת": "Approved road",
    "דרך משולבת": "Shared street",
    "שביל": "Path",
    "שטח ציבורי פתוח": "Public open space",
    "שטח פרטי פתוח": "Private open space",
    "מבנים ומוסדות ציבור": "Public buildings",
    "קרקע חקלאית": "Farmland",
    "מסחר": "Shops",
    "תעסוקה": "Offices and work",
    'יעוד עפ"י תכנית מאושרת אחרת': "As in another approved plan",
}
NOT_IN_FORCE = {"נדחתה", "בוטלה", "לא רלוונטי"}  # rejected, cancelled, not relevant
PLAN_DOES_NOT_APPLY = "999"
ZONING_COLUMNS = (
    "מספר תכנית",
    "שם תכנית",
    "סטטוס התכנית",
    "שם הישות",
    "קוד הישות",
    "מספר תא שטח",
    "קישור לתוכנית",
    "תאריך דגימה",
)


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(a))


def _bbox(lat: float, lon: float, metres: float) -> str:
    dlat = metres / 111_320
    dlon = metres / (111_320 * math.cos(math.radians(lat)))
    return f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"


def _point(found_point: dict | None) -> tuple[float, float] | None:
    if not found_point or found_point.get("lat") is None or found_point.get("lon") is None:
        return None
    return float(found_point["lat"]), float(found_point["lon"])


# -- shelters -------------------------------------------------------------------------------


def _feature_points(feature: dict):
    geom = feature.get("geometry") or {}
    coords = geom.get("coordinates") or []
    if geom.get("type") == "Point":
        coords = [coords]
    elif geom.get("type") != "MultiPoint":
        return
    for c in coords:
        if len(c) >= 2:
            yield float(c[1]), float(c[0])


def shelters(fetch, found_point: dict | None, radius_m: float = SHELTER_RADIUS_M) -> dict:
    """Shelters within radius_m, nearest first, each {lat, lon, m}. `capped` is True when a
    layer had more shelters in the box than over.org.il returned, so the count is a floor."""
    here = _point(found_point)
    if here is None:
        return {"items": [], "capped": False}
    lat, lon = here
    seen: dict[tuple[float, float], dict] = {}
    capped = False
    for layer in SHELTER_LAYERS:
        page = fetch(
            layer,
            (("bbox", _bbox(lat, lon, radius_m * 1.05)), ("columns", "objectId"), ("limit", 2000)),
        )
        capped = capped or bool((page or {}).get("exceededTransferLimit"))
        for f in (page or {}).get("features") or []:
            for plat, plon in _feature_points(f):
                key = (round(plat, 5), round(plon, 5))  # about a metre: the layers repeat points
                if key in seen:
                    continue
                m = distance_m(lat, lon, plat, plon)
                if m <= radius_m:
                    seen[key] = {"lat": plat, "lon": plon, "m": m}
    items = sorted(seen.values(), key=lambda s: s["m"])
    return {"items": items, "capped": capped}


# -- airport noise --------------------------------------------------------------------------


def airport_noise(fetch, found_point: dict | None) -> list[dict]:
    """The airport noise bands the point falls in: [{airfield, ldn}], loudest first."""
    here = _point(found_point)
    if here is None:
        return []
    lat, lon = here
    page = fetch(
        NOISE_LAYER,
        (("bbox", _bbox(lat, lon, 20)), ("columns", "ldn,name"), ("limit", 50)),
    )
    spot = Point(lon, lat)
    out = []
    for f in (page or {}).get("features") or []:
        if not f.get("geometry") or not shape(f["geometry"]).covers(spot):
            continue
        props = f.get("properties") or {}
        out.append(
            {
                "airfield": str(props.get("name") or "").strip(),
                "ldn": str(props.get("ldn") or "").strip(),
            }
        )
    unique = {(o["airfield"], o["ldn"]): o for o in out}.values()
    return sorted(unique, key=lambda o: _ldn_floor(o["ldn"]), reverse=True)


def _ldn_floor(ldn: str) -> int:
    digits = "".join(ch if ch.isdigit() else " " for ch in ldn).split()
    return int(digits[0]) if digits else 0


# -- zoning ---------------------------------------------------------------------------------


def zoning(fetch, found_point: dict | None) -> pd.DataFrame:
    """Land use the digital plans on mavat give the spot, one row per plan and use."""
    here = _point(found_point)
    if here is None:
        return pd.DataFrame()
    lat, lon = here
    page = fetch(
        ZONING_LAYER,
        (("bbox", _bbox(lat, lon, 3)), ("columns", ",".join(ZONING_COLUMNS)), ("limit", 200)),
    )
    spot = Point(lon, lat)
    rows = []
    for f in (page or {}).get("features") or []:
        props = f.get("properties") or {}
        if not f.get("geometry") or not shape(f["geometry"]).covers(spot):
            continue
        status = str(props.get("סטטוס התכנית") or "").strip()
        if (
            str(props.get("קוד הישות") or "").strip() == PLAN_DOES_NOT_APPLY
            or status in NOT_IN_FORCE
        ):
            continue
        rows.append({c: str(props.get(c) or "").strip() for c in ZONING_COLUMNS})
    frame = pd.DataFrame(rows, columns=list(ZONING_COLUMNS))
    if frame.empty:
        return frame
    # mavat is sampled now and then; keep the newest sample of each plan's use on the spot.
    frame = frame.sort_values("תאריך דגימה").drop_duplicates(
        ["מספר תכנית", "שם הישות", "מספר תא שטח"], keep="last"
    )
    approved = frame["סטטוס התכנית"].eq("אישור")
    frame = frame.assign(_approved=approved).sort_values(
        ["_approved", "מספר תכנית"], ascending=[False, True]
    )
    link = frame["קישור לתוכנית"].where(
        frame["קישור לתוכנית"].str.startswith("https://mavat.iplan.gov.il/"), None
    )
    return pd.DataFrame(
        {
            "Plan": frame["מספר תכנית"],
            "Plan name": frame["שם תכנית"],
            "Status": frame["סטטוס התכנית"].map(lambda s: PLAN_STATUS.get(s, s)),
            "Land use": frame["שם הישות"].map(lambda s: LAND_USE.get(s, s)),
            "Plot": frame["מספר תא שטח"],
            "Plan on mavat": link,
        }
    ).reset_index(drop=True)


# -- police cases ---------------------------------------------------------------------------


def _search(fetch, dataset: str, filters: dict, fields: str, limit: int, offset: int = 0) -> dict:
    page = fetch(
        f"/api/append/{dataset}/datastore_search",
        (
            ("filters", json.dumps(filters, ensure_ascii=False, sort_keys=True)),
            ("fields", fields),
            ("limit", limit),
            ("offset", offset),
        ),
    )
    return (page or {}).get("result") or {}


def _count(fetch, dataset: str, filters: dict) -> int:
    total = _search(fetch, dataset, filters, "Year", 1).get("total")
    return int(total or 0)


def crime(fetch, stat_area: dict | None, town_code: str) -> dict:
    """Police case counts for the address's 2011 statistical area, or the town when the area
    is unknown. Returns {"level", "area", "years": [{year, total, town_total, groups}]}."""
    socio = (stat_area or {}).get("socio") or {}
    area_code = str(socio.get("yishuv_stat") or "").strip()
    town = str(town_code or "").strip()
    years = []
    area_name = ""
    for year, dataset in CRIME_DATASETS.items():
        town_total = _count(fetch, dataset, {"YeshuvKod": int(town)}) if town.isdigit() else None
        groups: dict[str, int] = {}
        if area_code.isdigit():
            rows: list[dict] = []
            while len(rows) < CRIME_MAX_ROWS:
                result = _search(
                    fetch,
                    dataset,
                    {"StatisticAreaKod": int(area_code)},
                    "StatisticGroupKod,StatisticGroup,StatisticArea",
                    CRIME_PAGE,
                    len(rows),
                )
                batch = result.get("records") or []
                rows.extend(batch)
                if len(batch) < CRIME_PAGE:
                    break
            for r in rows:
                code = str(r.get("StatisticGroupKod") or "").strip()
                name = CRIME_GROUPS.get(code) or str(r.get("StatisticGroup") or code).strip()
                groups[name] = groups.get(name, 0) + 1
                area_name = area_name or str(r.get("StatisticArea") or "").strip()
            total = len(rows)
        elif town.isdigit():
            total = town_total or 0
            if not years:  # the split by group costs a request per group: newest year only
                for code, name in CRIME_GROUPS.items():
                    n = _count(
                        fetch, dataset, {"YeshuvKod": int(town), "StatisticGroupKod": int(code)}
                    )
                    if n:
                        groups[name] = n
                if total > sum(groups.values()):
                    groups["Other"] = total - sum(groups.values())
        else:
            continue
        years.append(
            {
                "year": year,
                "total": total,
                "town_total": town_total,
                "groups": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
            }
        )
    level = "area" if area_code.isdigit() else "town"
    return {"level": level, "area": area_name, "years": years}


def crime_frame(result: dict) -> pd.DataFrame:
    """One row per offence group plus an "All cases" row, one column per year. A year with
    no split by group shows only its total."""
    years = result.get("years") or []
    groups: list[str] = []
    for y in years:
        groups += [g for g in y["groups"] if g not in groups]
    data: dict[str, list] = {"Offence group": groups + ["All cases"]}
    for y in years:
        split = [y["groups"].get(g, 0) if y["groups"] else None for g in groups]
        # whole-number column that can hold blanks, so counts never show as 40.0
        data[str(y["year"])] = pd.array(split + [y["total"]], dtype="Int64")
    return pd.DataFrame(data)
