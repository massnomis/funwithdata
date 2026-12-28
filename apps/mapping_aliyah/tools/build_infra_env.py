#!/usr/bin/env python3
"""Build infra_env.json for Mapping Aliyah expansion (infra/env/military slice).

Inputs are cached by fetch_sources.py (+ cache/gtfs.zip, MOT GTFS) and the
existing localities.geojson.gz. No live-site writes. See REPORT.md for
sources/licences. OSM data: (c) OpenStreetMap contributors, ODbL.
"""
import csv, gzip, io, json, math, os, re, zipfile
from collections import Counter, defaultdict

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = APP
CACHE = os.path.join(APP, ".cache", "infra-env")
LOCALITIES = os.path.join(APP, "data", "localities.geojson.gz")
R = 6371.0088

def hav(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def ring_centroid(ring):
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        f = x1 * y2 - x2 * y1
        a += f; cx += (x1 + x2) * f; cy += (y1 + y2) * f
    if abs(a) < 1e-12:
        return (sum(p[0] for p in ring) / len(ring),
                sum(p[1] for p in ring) / len(ring), 0.0)
    return cx / (3 * a), cy / (3 * a), abs(a) / 2

def feature_centroid(geom):
    if geom["type"] == "Point":
        return geom["coordinates"][1], geom["coordinates"][0]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    best = None
    for poly in polys:
        lon, lat, area = ring_centroid(poly[0])
        if best is None or area > best[2]:
            best = (lon, lat, area)
    return best[1], best[0]

def in_area(lat, lon):
    """Israel + Palestinian territories + Golan, roughly; drops Jordan/Lebanon/Egypt/Syria."""
    if not (29.45 <= lat <= 33.35 and 34.15 <= lon <= 35.95):
        return False
    if lat > 33.05 and lon < 35.55:   # Lebanon
        return False
    if lon > 35.75 and lat < 32.6:    # Jordan (east of Jordan valley/Dead Sea)
        return False
    if lat < 32.0 and lon > 35.6:     # Jordan east of Dead Sea / Arava
        return False
    if lat < 31.0 and lon > 35.2:     # Jordan Negev/Aqaba side
        return False
    if lat < 29.65 and (lon > 34.98 or lon < 34.9):  # Aqaba / Taba, keep Eilat
        return False
    return True

def load_osm(name):
    d = json.load(open(os.path.join(CACHE, f"osm_{name}.json")))
    out = []
    for e in d["elements"]:
        lat = e.get("lat") or e.get("center", {}).get("lat")
        lon = e.get("lon") or e.get("center", {}).get("lon")
        if lat is None:
            continue
        out.append({"lat": lat, "lon": lon, "tags": e.get("tags", {}),
                    "osm": f"{e['type']}/{e['id']}"})
    return out, d.get("osm3s", {}).get("timestamp_osm_base")

def pt(e, kind=None, extra=None):
    t = e["tags"]
    p = {"name": t.get("name:en") or t.get("name"),
         "name_he": t.get("name:he") or (t.get("name") if re.search(r"[֐-׿]", t.get("name", "")) else None),
         "lat": round(e["lat"], 5), "lon": round(e["lon"], 5)}
    if kind: p["kind"] = kind
    if extra: p.update({k: v for k, v in extra.items() if v})
    return {k: v for k, v in p.items() if v is not None}

def dedupe(points, km=0.6):
    kept = []
    for p in points:
        if any((p["name"] == q["name"] or
                (p.get("name_he") and p.get("name_he") == q.get("name_he")))
               and hav(p["lat"], p["lon"], q["lat"], q["lon"]) < km for q in kept):
            continue
        kept.append(p)
    return kept

# ---------- ITM (EPSG:2039) -> WGS84, inverse transverse Mercator ----------
def itm_to_wgs84(x, y):
    a, f = 6378137.0, 1 / 298.257222101
    lat0, lon0, k0 = math.radians(31.7343936111111), math.radians(35.2045169444444), 1.0000067
    fe, fn = 219529.584, 626907.39
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    m = (y - fn) / k0 + a * ((1 - e2 / 4 - 3 * e2**2 / 64) * lat0
          - (3 * e2 / 8 + 3 * e2**2 / 32) * math.sin(2 * lat0)
          + (15 * e2**2 / 256) * math.sin(4 * lat0))
    mu = m / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    lat = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
           + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
           + (151 * e1**3 / 96) * math.sin(6 * mu))
    n = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    rho = a * (1 - e2) / (1 - e2 * math.sin(lat) ** 2) ** 1.5
    t, c = math.tan(lat) ** 2, ep2 * math.cos(lat) ** 2
    d = (x - fe) / (n * k0)
    lat_out = lat - (n * math.tan(lat) / rho) * (d**2 / 2
              - (5 + 3 * t + 10 * c - 4 * c**2 - 9 * ep2) * d**4 / 24
              + (61 + 90 * t + 298 * c + 45 * t**2 - 252 * ep2 - 3 * c**2) * d**6 / 720)
    lon_out = lon0 + (d - (1 + 2 * t + c) * d**3 / 6
              + (5 - 2 * c + 28 * t - 8 * c**2 + 8 * ep2 + 24 * t**2) * d**5 / 120) / math.cos(lat)
    return math.degrees(lat_out), math.degrees(lon_out)

# ---------- GTFS ----------
def gtfs_bus_stops():
    """Return list of (lat, lon, set(route_short_name)) for stops served by bus routes."""
    z = zipfile.ZipFile(os.path.join(CACHE, "gtfs.zip"))
    def rows(fn):
        with z.open(fn) as fh:
            yield from csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
    routes = {r["route_id"]: r["route_short_name"] for r in rows("routes.txt")
              if r["route_type"] in ("3", "715")}          # bus / demand-responsive
    trip_route = {}
    for r in rows("trips.txt"):
        if r["route_id"] in routes:
            trip_route[r["trip_id"]] = routes[r["route_id"]]
    stop_routes = defaultdict(set)
    with z.open("stop_times.txt") as fh:
        rd = csv.reader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
        header = next(rd); ti, si = header.index("trip_id"), header.index("stop_id")
        for row in rd:
            name = trip_route.get(row[ti])
            if name:
                stop_routes[row[si]].add(name)
    stops = []
    for r in rows("stops.txt"):
        if r["stop_id"] in stop_routes and r["location_type"] != "1":
            stops.append((float(r["stop_lat"]), float(r["stop_lon"]),
                          stop_routes[r["stop_id"]]))
    return stops, len(routes)

# ---------- point-in-polygon with bbox grid ----------
class TownIndex:
    def __init__(self, towns):
        self.towns = towns
        self.grid = defaultdict(list)
        for i, t in enumerate(towns):
            polys = t["polys"]
            if not polys:
                continue
            xs = [p[0] for poly in polys for p in poly[0]]
            ys = [p[1] for poly in polys for p in poly[0]]
            t["bbox"] = (min(xs), min(ys), max(xs), max(ys))
            for gx in range(int(min(xs) * 20), int(max(xs) * 20) + 1):
                for gy in range(int(min(ys) * 20), int(max(ys) * 20) + 1):
                    self.grid[(gx, gy)].append(i)
    def containing(self, lat, lon):
        hits = []
        for i in self.grid.get((int(lon * 20), int(lat * 20)), []):
            t = self.towns[i]; x0, y0, x1, y1 = t["bbox"]
            if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                continue
            for poly in t["polys"]:
                ring, inside = poly[0], False
                for (xa, ya), (xb, yb) in zip(ring, ring[1:] + ring[:1]):
                    if (ya > lat) != (yb > lat) and \
                       lon < (xb - xa) * (lat - ya) / (yb - ya) + xa:
                        inside = not inside
                if inside:
                    hits.append(i); break
        return hits

# ---------- military filter (conservative; see REPORT exclusion log) ----------
MIL_EXCLUDE_TAGS = {"checkpoint", "bunker", "radar", "airfield", "danger_area",
                    "range", "office", "ammunition", "trench", "research",
                    "naval_base", "training_area", "yes", "yeshiva", "Headquarters"}
MIL_BAD = re.compile(
    r"missile|rocket|patriot|air.?defen[cs]e|anti.?air|\bAA\b|radar|sigint|intelligen|"
    r"mossad|shin bet|shabak|nuclear|reactor|atomic|chemical|biological|weapon|ammunition|"
    r"explosiv|special forces|commando|sayeret|cyber|satellite|air control|air force|"
    r"airbase|air base|naval|navy|checkpoint|crossing|outpost|prison|penitentiar|court|"
    r"headquarter|\bHQ\b|command|brigade|division|battalion|squadron|unit \d|"
    r"rafael|elbit|\bIMI\b|malam|glilot|sdot micha|palmachim|urim|1391|avital|"
    r"טיל|נ\"מ|מודיעין|גרעין|כור|נשק|תחמושת|חטיבה|גדוד|אוגדה|טייסת|סיירת|מפקדה|"
    r"פיקוד|מוצב|מחסום|מעבר|כלא|בית סוהר|רפאל|גלילות|שדמה|חיל האוויר|חיל הים|"
    r"יחידה|לוויין|סייבר|מטווח|בונקר|פילבוקס|הרוס|נטוש|חטיב|פלוג|מנהלת|צומת|security forces|tzumet|tzomet|givati|golani|חי\"ר|חר\"פ|רב\"צ|מקרפ|training|מתקן|בא\"פ|בט\"ר|בה\"ד|קריה|קריית ההדרכה", re.I)
MIL_KEEP_NAME = re.compile(r"^(camp|מחנה|בסיס)\b", re.I)

def military_layer(elements):
    kept, excluded = [], Counter()
    for e in elements:
        t = e["tags"]
        # Check EVERY name field: a sensitive/numbered Hebrew name must not
        # leak through an innocuous English one (and vice versa).
        name = e["tags"].get("name:en") or e["tags"].get("name", "")
        all_names = " ".join(
            str(t.get(k, "")) for k in ("name", "name:en", "name:he", "operator")
        )
        if not in_area(e["lat"], e["lon"]):
            excluded["outside_area"] += 1; continue
        if t.get("military") in MIL_EXCLUDE_TAGS:
            excluded[f"tag:{t['military']}"] += 1; continue
        if re.search(r"UNIFIL|UNDOF|United Nations|\bU\.N", name + t.get("operator", ""), re.I):
            excluded["un_foreign"] += 1; continue
        if MIL_BAD.search(all_names):
            excluded["sensitive_name_or_operator"] += 1; continue
        if t.get("military") not in ("base", "barracks") and not MIL_KEEP_NAME.search(name):
            excluded["not_named_camp_or_base"] += 1; continue
        if re.search(r"\d", all_names):        # numbered installations/units/posts
            excluded["numbered_installation"] += 1; continue
        kept.append(pt(e, kind="military_named"))
    return dedupe(kept, km=1.0), excluded

def main():
    feats = json.load(gzip.open(LOCALITIES))["features"]
    towns = []
    for f in feats:
        p, g = f["properties"], f["geometry"]
        lat, lon = feature_centroid(g)
        polys = (g["coordinates"] if g["type"] == "MultiPolygon"
                 else [g["coordinates"]] if g["type"] == "Polygon" else [])
        towns.append({"key": p["key"], "name": p["name"], "lat": lat, "lon": lon,
                      "population": p.get("population"), "polys": polys})
    print("towns", len(towns))

    rail_raw, osm_ts = load_osm("rail")
    rail = dedupe([pt(e, "rail_station") for e in rail_raw
                   if in_area(e["lat"], e["lon"])
                   and e["tags"].get("station") not in ("light_rail", "funicular", "subway")
                   and e["tags"].get("working") != "no"
                   and (e["tags"].get("name:en") or e["tags"].get("name"))
                   and not re.search(r"old|שרידים|היסטורי", e["tags"].get("name:en", "") + e["tags"].get("name", ""), re.I)
                   and (e["tags"].get("name:en") or "") not in
                       ("Jerusalem – Yitzhak Navon Railway Station",
                        "HaMifrats Central Station - HaEmek Line")], km=0.8)

    air_raw, _ = load_osm("airports")
    airports = []
    for e in air_raw:
        t = e["tags"]
        # Check EVERY name field: a sensitive/numbered Hebrew name must not
        # leak through an innocuous English one (and vice versa).
        name = e["tags"].get("name:en") or e["tags"].get("name", "")
        all_names = " ".join(
            str(t.get(k, "")) for k in ("name", "name:en", "name:he", "operator")
        )
        if not in_area(e["lat"], e["lon"]) or t.get("military") == "airfield":
            continue
        if re.search(r"air ?force|airbase|runway|airstrip|heliport|landing strip|RC Aircraft|טיסנים|מנחת", name, re.I):
            continue
        if not (t.get("iata") or t.get("aerodrome:type") in ("public", "international", "military/public")
                or "airport" in name.lower()):
            continue
        if name in ("Sde Teyman Airfield", "Ein Shemer Airfield", "Atarot Airport", "Meishar Airport"):
            continue
        airports.append(pt(e, "airport", {"iata": t.get("iata")}))
    airports = dedupe(airports)

    port_raw, _ = load_osm("ports")
    ports = dedupe([pt(e, "port") for e in port_raw
                    if in_area(e["lat"], e["lon"])
                    and (e["tags"].get("name:en") or "") not in ("", "dfh", "Port", "Aqaba")
                    and "Jordan to Egypt" not in (e["tags"].get("name") or "")], km=0.4)

    park_raw, _ = load_osm("parks")
    parks = []
    for e in park_raw:
        if not in_area(e["lat"], e["lon"]):
            continue
        t = e["tags"]
        kind = ("beach" if t.get("natural") == "beach" else
                "nature_reserve" if t.get("leisure") == "nature_reserve" else "protected_area")
        parks.append(pt(e, kind))
    parks = dedupe(parks, km=0.5)

    mil_raw, _ = load_osm("military")
    military, mil_excluded = military_layer(mil_raw)

    junc_raw, _ = load_osm("junctions")
    junctions = [pt(e, "motorway_junction") for e in junc_raw
                 if in_area(e["lat"], e["lon"]) and (e["tags"].get("name:en") or e["tags"].get("name"))]
    junctions = dedupe(junctions, km=0.3)

    # air-quality stations (MoEP list via data.gov.il; licence_id blank - flagged)
    air_stations = []
    for r in json.load(open(os.path.join(CACHE, "air_stations.json")))["records"]:
        if r.get("סוג התחנה") in ("ניידת", "מטאורולוגית") or not r.get("X") or not r.get("Y"):
            continue
        try:
            lat, lon = itm_to_wgs84(float(r["X"]), float(r["Y"]))
        except (TypeError, ValueError):
            continue
        if in_area(lat, lon):
            air_stations.append({"name_he": r.get("שם התחנה החדש"),
                                 "town_he": r.get("ישוב"),
                                 "station_type_he": r.get("סוג התחנה"),
                                 "lat": round(lat, 5), "lon": round(lon, 5),
                                 "kind": "air_quality_station"})

    stops, n_bus_routes = gtfs_bus_stops()
    print("gtfs bus stops", len(stops), "bus route records", n_bus_routes)
    idx = TownIndex(towns)
    bus = [ {"stops": 0, "routes": set()} for _ in towns ]
    # grid of town centroids for the 1.5 km fallback
    cent_grid = defaultdict(list)
    for i, t in enumerate(towns):
        cent_grid[(int(t["lon"] * 20), int(t["lat"] * 20))].append(i)
    for lat, lon, routes in stops:
        hits = set(idx.containing(lat, lon))
        gx, gy = int(lon * 20), int(lat * 20)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for i in cent_grid.get((gx + dx, gy + dy), []):
                    if hav(lat, lon, towns[i]["lat"], towns[i]["lon"]) <= 1.5:
                        hits.add(i)
        for i in hits:
            bus[i]["stops"] += 1
            bus[i]["routes"] |= routes

    acc = {}
    for r in json.load(open(os.path.join(CACHE, "accidents_muni.json")))["records"]:
        acc.setdefault(str(r["CITYCODE"]), r)
    crime = json.load(open(os.path.join(CACHE, "crime_2025_aggregate.json")))
    ben_gurion = next(p for p in airports if p.get("iata") == "TLV")

    def nearest(lat, lon, points):
        best = min(points, key=lambda p: hav(lat, lon, p["lat"], p["lon"]))
        return best, round(hav(lat, lon, best["lat"], best["lon"]), 1)

    def route_sort(s):
        m = re.match(r"(\d+)", s)
        return (int(m.group(1)) if m else 9999, s)

    out_towns, stats = {}, Counter()
    for i, t in enumerate(towns):
        code = t["key"][4:] if t["key"].startswith("cbs-") else t["key"]
        lat, lon = t["lat"], t["lon"]
        r_pt, r_km = nearest(lat, lon, rail)
        a_pt, a_km = nearest(lat, lon, airports)
        p_pt, p_km = nearest(lat, lon, ports)
        j_pt, j_km = nearest(lat, lon, junctions)
        beaches = [p for p in parks if p["kind"] == "beach"]
        reserves = [p for p in parks if p["kind"] != "beach"]
        b_pt, b_km = nearest(lat, lon, beaches)
        n_pt, n_km = nearest(lat, lon, reserves)
        aq_pt, aq_km = nearest(lat, lon, air_stations)
        rec = {
            "nearest_rail_km": r_km,
            "nearest_rail": {"name": r_pt["name"], "name_he": r_pt.get("name_he")},
            "bus_stops": bus[i]["stops"],
            "bus_routes_count": len(bus[i]["routes"]),
            "bus_routes_sample": sorted(bus[i]["routes"], key=route_sort)[:12],
            "ben_gurion_km": round(hav(lat, lon, ben_gurion["lat"], ben_gurion["lon"]), 1),
            "nearest_airport": {"name": a_pt["name"], "iata": a_pt.get("iata"), "km": a_km},
            "nearest_port": {"name": p_pt["name"], "km": p_km},
            "nearest_motorway_junction": {"name": j_pt["name"],
                                          "name_he": j_pt.get("name_he"), "km": j_km},
            "parks_near_10km": sum(1 for p in reserves
                                   if hav(lat, lon, p["lat"], p["lon"]) <= 10),
            "nearest_park_or_reserve": {"name": n_pt["name"], "km": n_km},
            "nearest_beach": {"name": b_pt["name"], "km": b_km},
        }
        if code in acc and t["key"].startswith("cbs-"):
            r = acc[code]
            rec["road_accidents_5y"] = {
                "accidents": r["SUMACCIDEN"], "dead": r["DEAD"],
                "severely_injured": r["SEVER_INJ"], "injured_total": r["INJTOTAL"],
                "pedestrians_injured": r["PEDESTRINJ"],
                "accidents_per_km2": round(r["ACC_INDEX"], 1) if r.get("ACC_INDEX") else None,
                "area_km2": round(r["AreaSQKM"], 2) if r.get("AreaSQKM") else None,
                "authority_type_he": r["MUNITYPE"], "period_end": str(r["YEARMONTH"])}
            stats["accidents_joined"] += 1
        if code in crime["by_locality_code"] and t["key"].startswith("cbs-"):
            files = crime["by_locality_code"][code]
            rec["crime_files_2025"] = {
                "investigation_files": files,
                "per_1000_residents": (round(files / t["population"] * 1000, 1)
                                       if t["population"] and t["population"] >= 5000 else None)}
            stats["crime_joined"] += 1
        out_towns[code] = rec
        stats["bus_stops_gt0"] += bus[i]["stops"] > 0
        stats["rail_within_5km"] += r_km <= 5

    doc = {
        "meta": {
            "built": "2026-12-28", "slice": "infrastructure/transport + environment/climate/safety + military (coarse named only)",
            "towns_keyed_by": "CBS locality code (bare, as in cbs_town_info.json); non-CBS places keep their full key",
            "town_count": len(out_towns),
            "distances": "straight-line km from locality outline centroid (largest polygon), not road/travel time",
            "bus_method": "MOT GTFS static: stops served by bus routes (route_type 3/715) inside the locality outline or within 1.5 km of its centroid; routes = distinct route_short_name at those stops (directions/variants share a short name)",
            "sources": [
                {"layer": "rail_stations/airports/ports/parks/junctions/military_named",
                 "source": "OpenStreetMap via Overpass, one bounded query per layer",
                 "licence": "ODbL 1.0 - (c) OpenStreetMap contributors, attribution + share-alike for derived databases",
                 "vintage": osm_ts},
                {"layer": "bus stops/routes", "source": "Ministry of Transport GTFS static feed (gtfs.mot.gov.il), file dated 2026-12-27",
                 "licence": "official feed published for public-transport information use; no explicit licence text in feed - attribute MOT, verify terms before redistribution beyond derived counts"},
                {"layer": "road_accidents_5y", "source": "data.gov.il accidents_municipal (MOT/CBS police-investigated accidents, 5 years to 2026-10)",
                 "licence": "other-open (data.gov.il terms, NOT CC BY) - attribute"},
                {"layer": "crime_files_2025", "source": "data.gov.il crime_records_data (Israel Police, 2025 file), aggregated by YeshuvKod",
                 "licence": "other-open (data.gov.il terms, NOT CC BY) - attribute"},
                {"layer": "air_quality_stations", "source": "data.gov.il air-stations (Ministry of Environmental Protection station list, 2024-04)",
                 "licence": "licence_id BLANK on data.gov.il - unverified; hold or verify before publishing"},
            ],
            "military_filter": "Whitelist only: military=base/barracks or landuse=military named Camp/מחנה/בסיס, minus sensitive-name/operator blocklist, numbered installations, UN/foreign, and all checkpoint/bunker/radar/airfield/naval/training/range/office tags. See REPORT.md exclusion log. Optional toggle layer only.",
            "stats": dict(stats),
            "point_counts": {"rail_stations": len(rail), "airports": len(airports),
                             "ports": len(ports), "parks": len(parks),
                             "motorway_junctions": len(junctions),
                                                          "military_named": len(military)},
            "military_excluded": dict(mil_excluded),
            "gtfs_bus_stops": len(stops),
        },
        "towns": out_towns,
        "points": {"rail_stations": rail, "airports": airports, "ports": ports,
                   "parks": parks,
                   "military_named": [{"name": p["name"], "name_he": p.get("name_he"),
                                       "lat": p["lat"], "lon": p["lon"]}
                                      for p in military]},
    }
    path = os.path.join(APP, "data", "extra", "infra_env.json")
    with open(path, "w") as fh:
        json.dump(doc, fh, ensure_ascii=False, separators=(",", ":"))
    print(json.dumps(doc["meta"], ensure_ascii=False, indent=1))
    print("size MB", round(os.path.getsize(path) / 1e6, 2))
    for code in ("5000", "3000", "4000", "9000", "2600", "99"):
        if code in out_towns:
            print(code, json.dumps(out_towns[code], ensure_ascii=False))

if __name__ == "__main__":
    main()
