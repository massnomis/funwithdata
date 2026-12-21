"""Turn the raw downloads into one GeoJSON of localities.

Pure functions only: tools/build_data.py does the downloading and calls these.
Geometry work happens in Israeli Transverse Mercator (EPSG:2039), which is in
metres, and the result is written in WGS84.

Sources:
- CBS localities file (data.gov.il): names, founding year, type, settlement
  movement, religion, population, coordinates. Covers Israel, the Golan
  Heights and Israeli settlements in the West Bank.
- CBS socioeconomic clusters (data.gov.il): 2019, per locality for places in
  regional councils and per local authority for towns and cities.
- OpenStreetMap: outlines (place areas, municipal boundaries, residential
  areas) and the Palestinian towns and villages the CBS file does not cover.
- Wikidata: founding year ("inception") and founder where CBS has none.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import shapely
from codes import LOCALITY_TYPES, NOT_LOCALITIES, RELIGIONS, family_of, movement_label
from eras import era_for, rgb
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.ops import polygonize, unary_union

Transform = Callable[[shapely.Geometry], shapely.Geometry]

# How far (metres) a CBS point may sit from an outline and still claim it.
NAMED_OUTLINE_REACH_M = 1500
RESIDENTIAL_REACH_M = 250
# Larger outlines than this are regions, not places (regional councils).
MAX_OUTLINE_KM2 = 400
# A Palestinian OSM place this close to a CBS locality is the same place.
SAME_PLACE_M = 400
SIMPLIFY_M = 10


# --------------------------------------------------------------------------- names


_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
from shared.names import match_key  # noqa: E402 - the build tool only; app.py never imports this


def normalize_name(name: str | None) -> str:
    """Fold a place name for matching (shared/names.match_key): the same town spelled two ways
    gives one key. Empty for an empty name."""
    return match_key(name)


def names_of(*values: str | None) -> frozenset[str]:
    return frozenset(n for n in (normalize_name(v) for v in values) if n)


def osm_names(tags: dict) -> frozenset[str]:
    return names_of(
        tags.get("name"),
        tags.get("name:he"),
        tags.get("name:en"),
        tags.get("name:ar"),
        tags.get("old_name"),
        tags.get("alt_name"),
    )


# --------------------------------------------------------------------------- CBS


def parse_year(value) -> int | None:
    """'1955.0' -> 1955. CBS leaves the year empty for old localities."""
    if value in (None, ""):
        return None
    try:
        year = int(float(value))
    except (TypeError, ValueError):
        return None
    return year or None


def parse_itm(value) -> tuple[int, int] | None:
    """CBS packs ITM east and north into one 12-digit number.

    174014614251 -> (174014, 614251).
    """
    if value in (None, ""):
        return None
    digits = str(int(float(value)))
    if len(digits) != 12:
        return None
    return int(digits[:6]), int(digits[6:])


def _int_or_none(value) -> int | None:
    try:
        return None if value in (None, "") else int(float(value))
    except (TypeError, ValueError):
        return None


def _cbs_region(record: dict) -> str:
    if record.get("שם מחוז") == "אזור יהודה ושומרון":
        return "West Bank (Israeli locality)"
    if record.get("שם נפה") == "גולן":
        return "Golan Heights"
    return "Israel"


@dataclass
class Locality:
    key: str
    name_en: str
    name_he: str
    name_ar: str
    east: float
    north: float
    region: str
    founded: int | None = None
    year_source: str = ""
    type_label: str = ""
    family: str = ""
    movement: str = ""
    religion: str = ""
    population: int | None = None
    population_source: str = ""
    socio_cluster: int | None = None
    socio_source: str = ""
    founded_by: str = ""
    wikidata: str = ""
    municipal: str = ""
    names: frozenset[str] = field(default_factory=frozenset)
    geometry: shapely.Geometry | None = None
    outline_source: str = ""


def cbs_localities(records: Iterable[dict]) -> list[Locality]:
    """Every CBS record that is a place people live in and has coordinates."""
    out = []
    for r in records:
        type_code = _int_or_none(r.get("צורת יישוב שוטפת - ארעי"))
        if type_code in NOT_LOCALITIES:
            continue
        itm = parse_itm(r.get("קואורדינטות"))
        if itm is None:
            continue
        year = parse_year(r.get("שנת ייסוד"))
        name_en = (r.get("שם יישוב באנגלית") or r.get("תעתיק") or "").strip()
        name_he = (r.get("שם יישוב") or "").strip()
        population = _int_or_none(r.get("סך הכל אוכלוסייה 2023 - ארעי"))
        out.append(
            Locality(
                key=f"cbs-{_int_or_none(r.get('סמל יישוב'))}",
                name_en=name_en.title() if name_en.isupper() else name_en,
                name_he=name_he,
                name_ar="",
                east=itm[0],
                north=itm[1],
                region=_cbs_region(r),
                founded=year,
                year_source="CBS" if year else "",
                type_label=LOCALITY_TYPES.get(type_code, ""),
                family=family_of(type_code),
                movement=movement_label(_int_or_none(r.get("השתייכות ארגונית"))),
                religion=RELIGIONS.get(_int_or_none(r.get("דת יישוב")), ""),
                population=population,
                population_source="CBS 2023" if population else "",
                municipal=(r.get("שם מעמד מונציפאלי") or "").strip(),
                names=names_of(name_he, name_en, r.get("תעתיק")),
            )
        )
    return out


def cbs_code(locality: Locality) -> int | None:
    return int(locality.key[4:]) if locality.key.startswith("cbs-") else None


# The welfare ministry's authority table spells some names differently from
# CBS. Its name on the left, the CBS locality name on the right.
AUTHORITY_ALIASES: dict[str, str] = {
    "באקה אל-גרביה - גת": "באקה אל-גרביה",
    "בועינה-נג'דאת": "בועיינה-נוג'ידאת",
    "בוקעתא": "בוקעאתא",
    "בית אריה": "בית אריה-עופרים",
    "בשמת טבעון": "בסמת טבעון",
    "ג'וליס": "ג'ולס",
    "ג'סר אל זרקא": "ג'סר א-זרקא",
    "גוש-חלב": "ג'ש (גוש חלב)",
    "גני תקוה": "גני תקווה",
    "חצור": "חצור הגלילית",
    "טירת הכרמל": "טירת כרמל",
    "יבניאל": "יבנאל",
    "יהוד - נווה  אפרים": "יהוד-מונוסון",
    "יוקנעם": "יקנעם עילית",
    "ינוח - ג'ת": "יאנוח-ג'ת",
    "כאוכב אל היג'": "כאוכב אבו אל-היג'א",
    "כסייפא": "כסיפה",
    "כעביה-טבאש": "כעביה-טבאש-חג'אג'רה",
    "מ.מ  כאבול": "כאבול",
    "מג'ד אל שאמס": "מג'דל שמס",
    "מכאר-ג'דידה": "ג'דיידה-מכר",
    "מעיליה": "מעיליא",
    "מעלה עירון / זלפה": "מעלה עירון",
    "סג'ור": "סאג'ור",
    "עוספיה": "עספיא",
    "עין קיניה": "עין קנייא",
    "ערערה- הנגב": "ערערה-בנגב",
    "פאסוטה": "פסוטה",
    "פקיעין": "פקיעין (בוקייעה)",
    "פרדיס": "פוריידיס",
    "פתח תקוה": "פתח תקווה",
    "תל אביב": "תל אביב -יפו",
}


def attach_socioeconomic(
    localities: list[Locality], per_locality: Iterable[dict], per_authority: Iterable[dict]
) -> None:
    """Add the CBS socioeconomic cluster (1 = lowest, 10 = highest).

    Places in regional councils have their own cluster. Towns and cities are
    their own local authority, so they take the authority's cluster, matched
    by name, from the latest year in that table.
    """
    by_code = {}
    for r in per_locality:
        code, cluster = _int_or_none(r.get("LOCALITY SYMBOL")), _int_or_none(r.get("ESHKOL 2019"))
        if code is not None and cluster:
            by_code[code] = cluster
    rows = list(per_authority)
    latest = max((str(r.get("שנה")) for r in rows), default=None)
    by_name = {}
    for r in rows:
        cluster = _int_or_none(r.get("אשכול חברתי כלכלי"))
        if str(r.get("שנה")) == latest and cluster:
            name = (r.get("שם רשות") or "").strip()
            by_name[normalize_name(AUTHORITY_ALIASES.get(name, name))] = cluster

    for loc in localities:
        code = cbs_code(loc)
        if code in by_code:
            loc.socio_cluster, loc.socio_source = by_code[code], "CBS 2019, locality"
        elif loc.municipal in ("עירייה", "מועצה מקומית"):
            cluster = by_name.get(normalize_name(loc.name_he))
            if cluster:
                loc.socio_cluster = cluster
                loc.socio_source = f"CBS {latest}, local authority"


# --------------------------------------------------------------------------- OSM


@dataclass
class Outline:
    osm_id: str
    kind: str  # "boundary", "place" or "residential"
    names: frozenset[str]
    geometry: shapely.Geometry
    wikidata: str = ""


def _ring(points: list[dict]) -> list[tuple[float, float]]:
    return [(p["lon"], p["lat"]) for p in points if p]


def element_geometry(element: dict) -> shapely.Geometry | None:
    """A polygon from an Overpass `out geom` way or multipolygon relation."""
    if element["type"] == "way":
        coords = _ring(element.get("geometry") or [])
        if len(coords) < 4 or coords[0] != coords[-1]:
            return None
        poly = Polygon(coords)
        return poly if poly.is_valid else poly.buffer(0)
    if element["type"] == "relation":
        outer, inner = [], []
        for m in element.get("members") or []:
            if m.get("type") != "way" or not m.get("geometry"):
                continue
            line = _ring(m["geometry"])
            if len(line) >= 2:
                (inner if m.get("role") == "inner" else outer).append(LineString(line))
        shells = list(polygonize(outer))
        if not shells:
            return None
        geom = unary_union(shells)
        holes = list(polygonize(inner))
        if holes:
            geom = geom.difference(unary_union(holes))
        return geom if geom.is_valid else geom.buffer(0)
    return None


def outlines(elements: Iterable[dict], to_itm: Transform) -> list[Outline]:
    """OSM areas in ITM, classed by what they are."""
    out = []
    for el in elements:
        tags = el.get("tags") or {}
        if tags.get("boundary") == "administrative":
            kind = "boundary"
        elif "place" in tags:
            kind = "place"
        elif tags.get("landuse") == "residential":
            kind = "residential"
        else:
            continue
        geom = element_geometry(el)
        if geom is None or geom.is_empty:
            continue
        geom = to_itm(geom)
        if geom.area > MAX_OUTLINE_KM2 * 1e6:
            continue
        out.append(
            Outline(
                osm_id=f"{el['type']}/{el['id']}",
                kind=kind,
                names=osm_names(tags),
                geometry=geom,
                wikidata=tags.get("wikidata", ""),
            )
        )
    return out


def assign_outlines(
    localities: list[Locality], areas: list[Outline], taken: set[int] | None = None
) -> set[int]:
    """Give each locality the OSM outline that is most surely its own.

    First pass: outlines whose name matches, nearest first. Second pass:
    unnamed-match residential areas that contain the point or nearly do.
    Each outline goes to one locality at most, nearest claim first, so
    neighbouring villages do not share a shape. Returns the indexes of the
    outlines now taken, to pass to a later call.
    """
    taken = set() if taken is None else taken
    if not areas:
        return taken
    tree = shapely.STRtree([a.geometry for a in areas])

    def claims(reach: float, wanted: Callable[[Locality, Outline], bool]):
        found = []
        for li, loc in enumerate(localities):
            if loc.geometry is not None:
                continue
            point = Point(loc.east, loc.north)
            for ai in tree.query(point, predicate="dwithin", distance=reach):
                area = areas[int(ai)]
                if wanted(loc, area):
                    found.append((area.geometry.distance(point), area.geometry.area, li, int(ai)))
        found.sort()
        for _, _, li, ai in found:
            loc = localities[li]
            if loc.geometry is not None or ai in taken:
                continue
            taken.add(ai)
            loc.geometry = areas[ai].geometry
            loc.outline_source = {
                "boundary": "OSM municipal boundary",
                "place": "OSM place outline",
                "residential": "OSM residential area",
            }[areas[ai].kind]
            if not loc.wikidata and areas[ai].wikidata:
                loc.wikidata = areas[ai].wikidata

    claims(NAMED_OUTLINE_REACH_M, lambda loc, a: bool(loc.names & a.names))
    claims(RESIDENTIAL_REACH_M, lambda loc, a: a.kind == "residential")
    return taken


def approximate_radius_m(population: int | None) -> float:
    """A circle roughly the size of a place of that population."""
    if not population:
        return 400.0
    return max(150.0, min(2500.0, 12.0 * math.sqrt(population)))


def fill_missing_outlines(localities: list[Locality]) -> None:
    for loc in localities:
        if loc.geometry is None:
            loc.geometry = Point(loc.east, loc.north).buffer(
                approximate_radius_m(loc.population), quad_segs=6
            )
            loc.outline_source = "Approximate circle (no OSM outline)"


def match_place_nodes(
    localities: list[Locality], nodes: list[dict], to_itm_xy: Callable
) -> dict[str, dict]:
    """The OSM place node for each locality: same name, within 3 km."""
    if not nodes:
        return {}
    xy = [to_itm_xy(n["lon"], n["lat"]) for n in nodes]
    tree = shapely.STRtree([Point(x, y) for x, y in xy])
    names = [osm_names(n.get("tags") or {}) for n in nodes]
    out = {}
    for loc in localities:
        point = Point(loc.east, loc.north)
        best = None
        for ni in tree.query(point, predicate="dwithin", distance=3000):
            ni = int(ni)
            if loc.names & names[ni]:
                d = math.dist(xy[ni], (loc.east, loc.north))
                if best is None or d < best[0]:
                    best = (d, ni)
        if best:
            out[loc.key] = nodes[best[1]]
    return out


def _region_for(lon: float) -> str:
    return "Gaza Strip" if lon < 34.6 else "West Bank"


def palestinian_localities(
    nodes: Iterable[dict], known: list[Locality], to_itm_xy: Callable
) -> list[Locality]:
    """Towns and villages in the Palestinian territories that CBS does not list.

    Nodes that are a CBS locality (same name nearby, or nearly the same spot)
    or that fall inside an outline already given to one are left out.
    """
    known_points = shapely.STRtree([Point(k.east, k.north) for k in known])
    known_shapes = [k.geometry for k in known if k.geometry is not None]
    shape_tree = shapely.STRtree(known_shapes) if known_shapes else None
    out = []
    for n in nodes:
        tags = n.get("tags") or {}
        east, north = to_itm_xy(n["lon"], n["lat"])
        point = Point(east, north)
        names = osm_names(tags)
        near = [
            known[int(i)] for i in known_points.query(point, predicate="dwithin", distance=3000)
        ]
        if any(k.names & names for k in near):
            continue
        if any(math.dist((k.east, k.north), (east, north)) < SAME_PLACE_M for k in near):
            continue
        if shape_tree is not None and len(shape_tree.query(point, predicate="within")):
            continue
        name_en = tags.get("name:en") or tags.get("int_name") or tags.get("name", "")
        population = _int_or_none(re.sub(r"[^\d]", "", tags.get("population", "")) or None)
        is_camp = "camp" in name_en.casefold() or tags.get("refugee") == "yes"
        place = tags.get("place", "")
        type_label = (
            "Refugee camp" if is_camp else {"city": "City", "town": "Town"}.get(place, "Village")
        )
        out.append(
            Locality(
                key=f"osm-node-{n['id']}",
                name_en=name_en,
                name_he=tags.get("name:he", ""),
                name_ar=tags.get("name:ar", "") or tags.get("name", ""),
                east=east,
                north=north,
                region=_region_for(n["lon"]),
                type_label=type_label,
                family="Palestinian town, village or camp",
                population=population,
                population_source="OpenStreetMap" if population else "",
                wikidata=tags.get("wikidata", ""),
                names=names,
            )
        )
    return out


# --------------------------------------------------------------------------- Wikidata


def wikidata_year(entity: dict) -> int | None:
    """Founding year from P571 (inception): the preferred value, else the earliest."""
    claims = (entity.get("claims") or {}).get("P571") or []
    years = []
    preferred = []
    for c in claims:
        time = (((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}).get("time")
        if not time:
            continue
        m = re.match(r"([+-])(\d+)-", time)
        if not m:
            continue
        year = int(m.group(2)) * (-1 if m.group(1) == "-" else 1)
        (preferred if c.get("rank") == "preferred" else years).append(year)
    pool = preferred or years
    return min(pool) if pool else None


def wikidata_founders(entity: dict) -> list[str]:
    """Item ids from P112 (founded by)."""
    out = []
    for c in (entity.get("claims") or {}).get("P112") or []:
        value = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
        if value.get("id"):
            out.append(value["id"])
    return out


def entity_label(entity: dict) -> str:
    labels = entity.get("labels") or {}
    for lang in ("en", "he", "ar"):
        if lang in labels:
            return labels[lang]["value"]
    return ""


def attach_wikidata(localities: list[Locality], entities: dict[str, dict]) -> None:
    for loc in localities:
        entity = entities.get(loc.wikidata)
        if not entity:
            continue
        if loc.founded is None:
            year = wikidata_year(entity)
            if year is not None:
                loc.founded, loc.year_source = year, "Wikidata"
        founders = [entity_label(entities[q]) for q in wikidata_founders(entity) if q in entities]
        loc.founded_by = ", ".join(f for f in founders if f)


# --------------------------------------------------------------------------- output


def format_year(year: int | None) -> str:
    if year is None:
        return ""
    return f"{-year} BCE" if year < 0 else str(year)


def feature(loc: Locality, to_wgs84: Transform) -> dict:
    geom = to_wgs84(loc.geometry.simplify(SIMPLIFY_M, preserve_topology=True))
    geom = shapely.set_precision(geom, 1e-5)
    era = era_for(loc.founded)
    return {
        "type": "Feature",
        "geometry": mapping(geom),
        "properties": {
            "key": loc.key,
            "name": loc.name_en or loc.name_he or loc.name_ar,
            "name_he": loc.name_he,
            "name_ar": loc.name_ar,
            "region": loc.region,
            "founded": loc.founded,
            "founded_text": format_year(loc.founded) or "not recorded",
            "year_source": loc.year_source,
            "era": era.label,
            "colour": rgb(era.hex),
            "type": loc.type_label,
            "family": loc.family,
            "movement": loc.movement,
            "religion": loc.religion,
            "population": loc.population,
            "population_source": loc.population_source,
            "socio_cluster": loc.socio_cluster,
            "socio_source": loc.socio_source,
            "founded_by": loc.founded_by,
            "wikidata": loc.wikidata,
            "outline": loc.outline_source,
        },
    }


def feature_collection(localities: list[Locality], to_wgs84: Transform) -> dict:
    # Biggest shapes first so small places draw on top and stay hoverable.
    ordered = sorted(localities, key=lambda loc: -loc.geometry.area)
    return {"type": "FeatureCollection", "features": [feature(loc, to_wgs84) for loc in ordered]}
