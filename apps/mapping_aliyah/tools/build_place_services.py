#!/usr/bin/env python3
"""Build place_services.json for Mapping Aliyah (housing/planning/education/health slice).

Sources (all aggregate; no personal data):
- data.gov.il datastore: MoE education institutions, CBS Census 2022 selected locality
  data, MoHousing Dira BeHanacha lotteries + public housing, MoH trauma centres,
  Survey of Israel academic/university layers (2016).
- OpenStreetMap via Overpass (ODbL): hospitals, pharmacies, clinics, universities/colleges.
  Counts by point-in-town-outline; OSM completeness varies - label as mapped counts.
- XPLAN (iplan ArcGIS, CC BY per data.gov.il) and ILA Michrazim (undocumented API) are
  catalogued in REPORT.md only: XPLAN host unreachable from build VM 2026-12-28
  (proxy disconnect), Michrazim API read-timeout. Re-probe from PC before adding.

Guards: refuses to write if any core source collapses below threshold, if town join
rate is implausible, or if output exceeds 3MB. Cache in ./cache; --offline rebuilds.
"""
import argparse, collections, csv, gzip, io, json, math, os, statistics, sys, time
import requests

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = APP
CACHE = os.path.join(APP, ".cache", "place-services")
GEOJSON = os.path.join(APP, "data", "localities.geojson.gz")
UA = {"User-Agent": "ziondata-mapping-aliyah/1.0 (open-data build; contact via ziondata.link)"}

DATASTORE = {  # name -> (resource_id, min_rows)
    "mosdot_edu": ("2055063b-93e8-4d6a-b2c5-c253d18c0cf6", 30000),
    "census2022": ("9a9e085f-3bc8-41df-b15f-be0daaf99e30", 3000),
    "dira_lotteries": ("7c8255d0-49ef-49db-8904-4cf917586031", 2000),
    "dira_no_lottery": ("ea93b3c9-15e2-4b74-a632-097ee53737e4", 0),
    "public_housing_stock": ("ece87d7d-d79f-4278-8559-921218bc2b6a", 700),
    "public_housing_vacant": ("c3a68837-9b7a-4ee7-bd92-130678dc8ae3", 500),
    "trauma_centres": ("dd974a58-fb15-43bb-9038-fa8cfe7cce31", 10),
    "academic_soi": ("b2970446-98e0-483a-86c1-7ec00170b386", 300),
    "universities_soi": ("1c53badd-f3e3-47c8-b89d-6024ef2e84d3", 40),
}

def fetch_datastore(name, rid, offline):
    path = os.path.join(CACHE, name + ".json")
    if offline or os.path.exists(path):
        if not os.path.exists(path):
            raise SystemExit(f"missing cache {path}")
        return json.load(open(path))
    records, offset = [], 0
    while True:
        r = requests.get("https://data.gov.il/api/3/action/datastore_search",
                         params={"resource_id": rid, "limit": 10000, "offset": offset},
                         headers=UA, timeout=60)
        r.raise_for_status()
        res = r.json()["result"]
        records += res["records"]
        if len(records) >= res["total"] or not res["records"]:
            break
        offset += len(res["records"]); time.sleep(0.5)
    os.makedirs(CACHE, exist_ok=True)
    json.dump(records, open(path, "w"), ensure_ascii=False)
    return records

def fetch_osm(offline):
    """One bounded Overpass query; returns [] on failure (catalogued, not fatal)."""
    path = os.path.join(CACHE, "osm_services.json")
    if os.path.exists(path):
        return json.load(open(path))
    if offline:
        return []
    q = """[out:json][timeout:50];
    (nwr["amenity"="hospital"](29.4,34.2,33.45,35.95);
     nwr["amenity"="pharmacy"](29.4,34.2,33.45,35.95);
     nwr["amenity"~"^(clinic|doctors)$"](29.4,34.2,33.45,35.95);
     nwr["amenity"~"^(university|college)$"](29.4,34.2,33.45,35.95););
    out center tags;"""
    try:
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q},
                          headers=UA, timeout=70)
        r.raise_for_status()
        els = r.json()["elements"]
    except Exception as e:
        print(f"WARN OSM Overpass failed, skipping: {e!r}", file=sys.stderr)
        return []
    os.makedirs(CACHE, exist_ok=True)
    json.dump(els, open(path, "w"), ensure_ascii=False)
    return els

# --- geometry helpers (no shapely/pyproj dependency) ---
def ring_centroid(ring):
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        f = x1 * y2 - x2 * y1; a += f; cx += (x1 + x2) * f; cy += (y1 + y2) * f
    if abs(a) < 1e-12:
        return (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring)), 0
    return (cx / (3 * a), cy / (3 * a)), abs(a) / 2

def polys_of(geom):
    return [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]

def town_centroid(geom):
    best, best_a = None, -1
    for poly in polys_of(geom):
        c, a = ring_centroid(poly[0])
        if a > best_a: best, best_a = c, a
    return best  # (lon, lat)

def point_in_ring(x, y, ring):
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside

def point_in_geom(x, y, geom):
    for poly in polys_of(geom):
        if point_in_ring(x, y, poly[0]) and not any(point_in_ring(x, y, h) for h in poly[1:]):
            return True
    return False

def haversine_km(lat1, lon1, lat2, lon2):
    p = math.radians
    h = math.sin(p(lat2-lat1)/2)**2 + math.cos(p(lat1))*math.cos(p(lat2))*math.sin(p(lon2-lon1)/2)**2
    return 2 * 6371.0088 * math.asin(math.sqrt(h))

def itm_to_wgs84(x, y):
    """EPSG:2039 (Israel TM, GRS80) inverse transverse Mercator."""
    a, f = 6378137.0, 1/298.257222101
    lat0, lon0, k0 = math.radians(31.7343936111111), math.radians(35.2045169444444), 1.0000067
    fe, fn = 219529.584, 626907.39
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    def meridian_arc(lat):
        return a * ((1 - e2/4 - 3*e2**2/64 - 5*e2**3/256) * lat
                    - (3*e2/8 + 3*e2**2/32 + 45*e2**3/1024) * math.sin(2*lat)
                    + (15*e2**2/256 + 45*e2**3/1024) * math.sin(4*lat)
                    - (35*e2**3/3072) * math.sin(6*lat))
    m = meridian_arc(lat0) + (y - fn) / k0
    mu = m / (a * (1 - e2/4 - 3*e2**2/64 - 5*e2**3/256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    fp = (mu + (3*e1/2 - 27*e1**3/32) * math.sin(2*mu) + (21*e1**2/16 - 55*e1**4/32) * math.sin(4*mu)
          + (151*e1**3/96) * math.sin(6*mu) + (1097*e1**4/512) * math.sin(8*mu))
    sf, cf, tf = math.sin(fp), math.cos(fp), math.tan(fp)
    n1 = a / math.sqrt(1 - e2 * sf**2)
    r1 = a * (1 - e2) / (1 - e2 * sf**2) ** 1.5
    t1, c1 = tf**2, ep2 * cf**2
    d = (x - fe) / (n1 * k0)
    lat = fp - (n1 * tf / r1) * (d**2/2 - (5 + 3*t1 + 10*c1 - 4*c1**2 - 9*ep2) * d**4/24
                                 + (61 + 90*t1 + 298*c1 + 45*t1**2 - 252*ep2 - 3*c1**2) * d**6/720)
    lon = lon0 + (d - (1 + 2*t1 + c1) * d**3/6
                  + (5 - 2*c1 + 28*t1 - 8*c1**2 + 8*ep2 + 24*t1**2) * d**5/120) / cf
    return round(math.degrees(lat), 6), round(math.degrees(lon), 6)

def num(v):
    try:
        f = float(str(v).replace(",", "").strip())
        return int(f) if f == int(f) else round(f, 3)
    except (TypeError, ValueError):
        return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    data = {}
    for name, (rid, min_rows) in DATASTORE.items():
        data[name] = fetch_datastore(name, rid, args.offline)
        if len(data[name]) < min_rows:
            raise SystemExit(f"GUARD: {name} collapsed to {len(data[name])} rows (<{min_rows})")
        print(name, len(data[name]))

    geo = json.load(gzip.open(GEOJSON, "rt"))
    towns, geoms, centroids, name_he_to_code = {}, {}, {}, {}
    for feat in geo["features"]:
        key = feat["properties"]["key"]
        if not key.startswith("cbs-"):
            continue
        code = key[4:]
        towns[code] = {}
        geoms[code] = feat["geometry"]
        centroids[code] = town_centroid(feat["geometry"])
        he = (feat["properties"].get("name_he") or "").strip()
        if he:
            name_he_to_code.setdefault(he, []).append(code)
    unique_he = {k: v[0] for k, v in name_he_to_code.items() if len(v) == 1}
    print("cbs towns", len(towns))
    if len(towns) < 1200:  # 1,264 of 1,708 places carry cbs- keys; rest are OSM-only
        raise SystemExit("GUARD: town list collapsed")

    # Education institutions: counts by locality code (SEMEL_ISHUV_PNIM == CBS code)
    edu_stats = collections.Counter()
    for r in data["mosdot_edu"]:
        code = str(r.get("SEMEL_ISHUV_PNIM") or "")
        edu_stats["total"] += 1
        if r.get("TEUR_STATUS") != "פעיל" or code not in towns:
            edu_stats["inactive_or_unjoined"] += 1; continue
        edu_stats["joined_active"] += 1
        e = towns[code].setdefault("education_2026", {"institutions": 0, "by_framework_he": {}, "by_stage_he": {}, "by_supervision_he": {}})
        e["institutions"] += 1
        for field, src in [("by_framework_he", "TEUR_TAT_SUG_MISGERET"), ("by_stage_he", "TEUR_SHLAV_HINUH"), ("by_supervision_he", "TEUR_PIKOH1")]:
            v = (r.get(src) or "").strip()
            if v: e[field][v] = e[field].get(v, 0) + 1
    if edu_stats["joined_active"] < 25000:
        raise SystemExit(f"GUARD: education join collapsed {edu_stats}")

    # Census 2022 extra fields not in current town card (locality rows only)
    census_fields = {"pop_density_per_km2": "pop_density", "dependency_ratio": "DependencyRatio",
                     "households_total_approx": "hh_total_approx", "foreigners_pcnt": "Foreign_pcnt",
                     "institutional_residents_pcnt": "inst_pcnt", "sex_ratio_m_per_100f": "sexRatio",
                     "households_2plus_cars_pcnt": "Vehicle2up_pcnt", "parking_pcnt": "Parking_pcnt",
                     "computers_per_household_avg": "Computer_avg",
                     "difficulty_functioning_age5plus_pcnt": "koshi5_pcnt",
                     "difficulty_functioning_age65plus_pcnt": "koshi65_pcnt"}
    census_joined = 0
    for r in data["census2022"]:
        code = str(r.get("LocalityCode") or "")
        if code not in towns or r.get("StatArea") not in (None, "", 0):
            continue
        vals = {k: num(r.get(src)) for k, src in census_fields.items()}
        vals = {k: v for k, v in vals.items() if v is not None}
        if vals:
            towns[code]["census2022_extra"] = vals; census_joined += 1

    # Dira BeHanacha lotteries by LamasCode (= CBS locality code)
    dira = collections.defaultdict(list)
    for r in data["dira_lotteries"]:
        code = str(r.get("LamasCode") or "")
        if code in towns: dira[code].append(r)
    for code, rows in dira.items():
        units = sum(num(r.get("LotteryHousingUnits")) or 0 for r in rows)
        subs = sum(num(r.get("Subscribers")) or 0 for r in rows)
        prices = [num(r.get("PriceForMeter")) for r in rows]
        prices = [p for p in prices if p]
        statuses = collections.Counter((r.get("LotteryStatusValue") or "").strip() for r in rows)
        towns[code]["dira_behanacha"] = {
            "lotteries_total": len(rows), "housing_units_total": units,
            "subscribers_total": subs,
            "subscribers_per_unit": round(subs / units, 2) if units else None,
            "median_price_per_m2_nis": int(statistics.median(prices)) if prices else None,
            "by_status_he": dict(statuses.most_common())}

    # Public housing: vacant by code; stock by exact unique Hebrew name join
    vacant = collections.Counter(str(r.get("CityLmsCode") or "") for r in data["public_housing_vacant"])
    for code, n in vacant.items():
        if code in towns:
            towns[code].setdefault("public_housing", {})["vacant_units"] = n
    stock_unmatched = []
    room_fields = ["NoRooms","OneRooms","TwoRooms","ThreeRooms","FourRooms","FiveRooms","SixRooms","SevenRooms","EightRooms","NineRooms","TenRooms","MoreRooms"]
    stock = collections.defaultdict(lambda: collections.Counter())
    for r in data["public_housing_stock"]:
        code = unique_he.get((r.get("CityLMSName") or "").strip())
        if not code:
            stock_unmatched.append(r.get("CityLMSName")); continue
        for f in room_fields: stock[code][f] += num(r.get(f)) or 0
    for code, c in stock.items():
        ph = towns[code].setdefault("public_housing", {})
        ph["stock_units"] = sum(c.values())
        ph["stock_by_rooms"] = {f: c[f] for f in room_fields if c[f]}

    # Trauma centres: count by cityCode (no coordinates in source; not hospitals)
    for r in data["trauma_centres"]:
        code = str(r.get("cityCode") or "")
        if code in towns:
            h = towns[code].setdefault("health", {})
            h["trauma_treatment_centres_moh"] = h.get("trauma_treatment_centres_moh", 0) + 1

    points = {"higher_ed_soi_2016": [], "hospitals_osm": [], "universities_colleges_osm": []}
    for layer, rows in [("academic_soi", data["academic_soi"]), ("universities_soi", data["universities_soi"])]:
        for r in rows:
            x, y = num(r.get("X")), num(r.get("Y"))
            if not x or not y: continue
            lat, lon = itm_to_wgs84(x, y)
            if not (29 < lat < 34 and 34 < lon < 36.5): continue
            code = str(r.get("SETL_CODE") or "")
            points["higher_ed_soi_2016"].append(
                {"name_he": r.get("NAME"), "lat": lat, "lon": lon, "cbs_code": code if code in towns else None,
                 "settlement_he": r.get("SETL_NAME"), "layer": layer})
            if code in towns:
                e = towns[code].setdefault("higher_ed_soi_2016", {"institutions": 0})
                e["institutions"] += 1

    # OSM services: hospital/university points; pharmacy/clinic counts via outline containment
    osm = fetch_osm(args.offline)
    osm_stats = collections.Counter()
    bboxes = {}
    for code, geom in geoms.items():
        xs, ys = [], []
        for poly in polys_of(geom):
            xs += [p[0] for p in poly[0]]; ys += [p[1] for p in poly[0]]
        bboxes[code] = (min(xs), min(ys), max(xs), max(ys))
    hospitals = []
    for el in osm:
        tags = el.get("tags") or {}
        lat = el.get("lat") or (el.get("center") or {}).get("lat")
        lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if lat is None or lon is None: continue
        amenity = tags.get("amenity")
        osm_stats[amenity] += 1
        name = tags.get("name:en") or tags.get("name") or ""
        if amenity == "hospital":
            # keep only hospitals inside a CBS town outline (drops Jordan/Lebanon/Gaza bbox spill)
            code = next((c for c, (x0, y0, x1, y1) in bboxes.items()
                         if x0 <= lon <= x1 and y0 <= lat <= y1 and point_in_geom(lon, lat, geoms[c])), None)
            if name and code:
                hospitals.append({"name": name, "name_he": tags.get("name:he") or tags.get("name"),
                                  "lat": round(lat, 6), "lon": round(lon, 6), "cbs_code": code,
                                  "emergency": tags.get("emergency"), "osm_id": f"{el['type']}/{el['id']}"})
                h = towns[code].setdefault("health", {})
                h["hospitals_osm_mapped"] = h.get("hospitals_osm_mapped", 0) + 1
        elif amenity in ("university", "college"):
            if name:
                points["universities_colleges_osm"].append(
                    {"name": name, "lat": round(lat, 6), "lon": round(lon, 6), "kind": amenity,
                     "osm_id": f"{el['type']}/{el['id']}"})
        elif amenity in ("pharmacy", "clinic", "doctors"):
            for code, (x0, y0, x1, y1) in bboxes.items():
                if x0 <= lon <= x1 and y0 <= lat <= y1 and point_in_geom(lon, lat, geoms[code]):
                    h = towns[code].setdefault("health", {})
                    k = "pharmacies_osm_mapped" if amenity == "pharmacy" else "clinics_doctors_osm_mapped"
                    h[k] = h.get(k, 0) + 1
                    osm_stats[amenity + "_in_town"] += 1
                    break
    points["hospitals_osm"] = hospitals
    if hospitals:
        for code, (lon, lat) in centroids.items():
            nearest = min(hospitals, key=lambda h: haversine_km(lat, lon, h["lat"], h["lon"]))
            h = towns[code].setdefault("health", {})
            h["nearest_mapped_hospital_osm"] = {
                "name": nearest["name"],
                "straight_line_km_from_town_centroid": round(haversine_km(lat, lon, nearest["lat"], nearest["lon"]), 2)}

    towns = {c: v for c, v in towns.items() if v}
    out = {
        "meta": {
            "built": "2026-12-28", "key": "CBS locality code (geojson key cbs-<code>)",
            "towns_with_data": len(towns),
            "sources": [
                {"id": "mosdot_edu", "name": "Ministry of Education institutions table (data.gov.il mosdot_edu)",
                 "vintage": "resource last modified 2026-10-05", "licence": "notspecified (License not specified) - CONFIRM before publishing counts",
                 "join": "SEMEL_ISHUV_PNIM = CBS code, active only", "stats": dict(edu_stats)},
                {"id": "census2022_extra", "name": "CBS Census 2022 selected data by locality (data.gov.il 2022)",
                 "vintage": "census day 2022-04-02 estimates", "licence": "other-open (data.gov.il terms, not CC BY)",
                 "join": "LocalityCode, locality rows only", "towns_joined": census_joined,
                 "note": "koshi fields = % reporting great difficulty/unable in daily functioning (CBS definition); verify label wording before UI. No rooms/crowding/dwelling-size fields exist in this selected file."},
                {"id": "dira_behanacha", "name": "MoHousing Dira BeHanacha periodic lottery data (data.gov.il mechir-lamishtaken)",
                 "vintage": "resource last modified 2026-12-27", "licence": "blank in CKAN - CONFIRM before publishing",
                 "join": "LamasCode = CBS code", "towns_joined": len(dira),
                 "no_lottery_file_rows": len(data["dira_no_lottery"])},
                {"id": "public_housing", "name": "MoHousing public housing stock + vacant units (data.gov.il diurtziburi)",
                 "vintage": "stock 2026-12-11, vacant 2026-12-25", "licence": "CC BY",
                 "join": "vacant CityLmsCode = CBS code; stock exact unique Hebrew name join",
                 "stock_unmatched_names": sorted(set(x for x in stock_unmatched if x))},
                {"id": "trauma_centres", "name": "Ministry of Health trauma treatment centres (data.gov.il trauma-centers)",
                 "vintage": "2026-12-28", "licence": "other-open", "join": "cityCode = CBS code",
                 "note": "17 community trauma-treatment centres, NOT general hospitals; no coordinates in source."},
                {"id": "higher_ed_soi_2016", "name": "Survey of Israel academic institutions + universities layers (data.gov.il academic/universities)",
                 "vintage": "2016-09-08 (stale)", "licence": "academic other-open; universities blank",
                 "join": "SETL_CODE; ITM coords converted EPSG:2039->WGS84"},
                {"id": "osm_services", "name": "OpenStreetMap amenity=hospital/pharmacy/clinic/doctors/university/college via Overpass",
                 "vintage": "fetched 2026-12-28", "licence": "ODbL (c) OpenStreetMap contributors",
                 "stats": dict(osm_stats),
                 "note": "Mapped counts only, completeness varies by place; pharmacy/clinic counted inside town outline; nearest mapped hospital (OSM amenity=hospital inside a town outline; may be private/specialist, not necessarily a general ER hospital) is straight-line from outline centroid, not travel time. Pharmacy/clinic OSM coverage is sparse (415 of 1,760 mapped pharmacies fell inside CBS town outlines) - show as mapped counts only, never as provision levels."},
                {"id": "xplan_catalogued_only", "name": "iplan XPLAN planning services (data.gov.il xplan/xplan_services)",
                 "licence": "CC BY per CKAN", "status": "BLOCKED from build VM 2026-12-28: ags.iplan.gov.il proxy disconnect on 3 URLs; re-probe from PC. Coverage: online plans filed from 2011, from entry-threshold stage; daily update per gov.il."},
                {"id": "michrazim_catalogued_only", "name": "ILA Michrazim land tenders (apps.land.gov.il/MichrazimSite)",
                 "licence": "undocumented API, no licence stated", "status": "Site HTTP 200 2026-12-28; API detail endpoint read-timeout (25s) from build VM; catalogue only, verify from PC, link out, do not republish booklets."},
            ],
            "blocked_or_absent": [
                "CBS average rent by locality: published only for large cities (>100k) + districts in quarterly CPI release; no data.gov.il dataset found. Catalogue for district/city strip, not per-town.",
                "CBS dwelling rooms/crowding/size by locality: not in Census 2022 selected locality file; no data.gov.il dataset found.",
                "Matriculation eligibility % by locality/authority: no open data.gov.il dataset (CKAN searches 0); MoE publishes national/authority picture via Tmuna Chinuchit site + FOI releases, not a bulk file. 2016 authority file exists (excellenceframework-loacal-2016, licence blank, stale).",
                "National clinics/pharmacies register with coordinates: none on data.gov.il (only city lists + cannabis-authorised pharmacies, 426 rows, city name only). OSM mapped counts used instead.",
                "Welfare/disability/elderly-living-alone by locality: Bituach Leumi recipients-by-locality files end 2014 (licence blank); census difficulty-functioning % used as health/welfare proxy.",
                "Higher-ed students by institution/locality: no open dataset found on data.gov.il.",
            ],
        },
        "towns": towns,
        "points": points,
    }
    # Licence-held blocks are not published: education counts (licence
    # notspecified), Dira BeHanacha (licence blank), SOI higher-ed 2016
    # (universities layer licence blank). They stay in the catalogue.
    for _t in out["towns"].values():
        for _k in ("education_2026", "dira_behanacha", "higher_ed_soi_2016"):
            _t.pop(_k, None)
        _extra = _t.pop("census2022_extra", {}) or {}
        for _k in ("parking_pcnt", "computers_per_household_avg"):
            if _extra.get(_k) is not None:
                _t[_k] = _extra[_k]
    out["points"] = {
        "hospitals": out["points"].get("hospitals_osm", []),
        "universities": out["points"].get("universities_colleges_osm", []),
    }
    blob = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    if len(blob) > 3_000_000:
        raise SystemExit(f"GUARD: output {len(blob)} bytes > 3MB")
    with open(os.path.join(APP, "data", "extra", "place_services.json"), "w") as f:
        f.write(blob)
    print(f"wrote place_services.json {len(blob)} bytes, towns={len(towns)}, "
          f"points={ {k: len(v) for k, v in points.items()} }")

if __name__ == "__main__":
    main()
