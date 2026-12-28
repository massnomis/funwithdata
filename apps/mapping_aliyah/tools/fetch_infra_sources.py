#!/usr/bin/env python3
"""Fetch (once, cached) Overpass + data.gov.il datastore sources for infra-env slice.
Polite: one bounded Overpass query per layer, sequential, with sleep between.
"""
import json, os, time, urllib.request, urllib.parse, urllib.error

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = APP
CACHE = os.path.join(APP, ".cache", "infra-env")
os.makedirs(CACHE, exist_ok=True)
BBOX = "29.2,34.0,33.45,36.05"  # S,W,N,E  Israel + Palestinian territories + Golan
UA = {"User-Agent": "ziondata-mapping-aliyah-research/0.1 (contact via ziondata.link)"}

OVERPASS = {
    "rail": f'[out:json][timeout:120];nwr[railway~"^(station|halt)$"]({BBOX});out center tags;',
    "airports": f'[out:json][timeout:120];nwr[aeroway=aerodrome][name]({BBOX});out center tags;',
    "ports": f'[out:json][timeout:120];(nwr[industrial=port][name]({BBOX});nwr[landuse=port][name]({BBOX});nwr[harbour=yes][name]({BBOX});nwr[amenity=ferry_terminal][name]({BBOX}););out center tags;',
    "parks": f'[out:json][timeout:180];(nwr[leisure=nature_reserve][name]({BBOX});nwr[boundary=national_park][name]({BBOX});nwr[boundary=protected_area][name]({BBOX});nwr[natural=beach][name]({BBOX}););out center tags;',
    "military": f'[out:json][timeout:180];(nwr[landuse=military][name]({BBOX});nwr[military][name]({BBOX}););out center tags;',
    "junctions": f'[out:json][timeout:120];node[highway=motorway_junction]({BBOX});out;',
}
ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter",
             "https://overpass.nchc.org.tw/api/interpreter"]

def fetch_overpass(name, query):
    path = os.path.join(CACHE, f"osm_{name}.json")
    if os.path.exists(path):
        print(name, "cached"); return
    data = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for ep in ENDPOINTS:
        try:
            req = urllib.request.Request(ep, data=data, headers=UA)
            with urllib.request.urlopen(req, timeout=240) as r:
                payload = r.read()
            d = json.loads(payload)
            if "elements" not in d:
                raise ValueError(str(d)[:200])
            open(path, "wb").write(payload)
            print(name, len(d["elements"]), "via", ep, "osm_timestamp",
                  d.get("osm3s", {}).get("timestamp_osm_base"))
            return
        except Exception as e:  # noqa
            last = e; print(name, "fail", ep, e); time.sleep(5)
    raise SystemExit(f"overpass {name} failed: {last}")

def datastore_all(resource_id, fname):
    path = os.path.join(CACHE, fname)
    if os.path.exists(path):
        print(fname, "cached"); return
    records, offset = [], 0
    while True:
        url = ("https://data.gov.il/api/3/action/datastore_search?"
               + urllib.parse.urlencode({"resource_id": resource_id, "limit": 5000, "offset": offset}))
        req = urllib.request.Request(url, headers=UA)
        d = json.load(urllib.request.urlopen(req, timeout=60))["result"]
        records += d["records"]
        if len(records) >= d["total"] or not d["records"]:
            break
        offset += 5000
    json.dump({"total": d["total"], "records": records}, open(path, "w"), ensure_ascii=False)
    print(fname, len(records), "/", d["total"])

def datastore_sql(sql, fname):
    path = os.path.join(CACHE, fname)
    if os.path.exists(path):
        print(fname, "cached"); return
    url = "https://data.gov.il/api/3/action/datastore_search_sql?" + urllib.parse.urlencode({"sql": sql})
    req = urllib.request.Request(url, headers=UA)
    d = json.load(urllib.request.urlopen(req, timeout=180))["result"]
    json.dump(d, open(path, "w"), ensure_ascii=False)
    print(fname, len(d["records"]))

def crime_aggregate(rid, fname):
    path = os.path.join(CACHE, fname)
    if os.path.exists(path):
        print(fname, "cached"); return
    from collections import Counter
    by_loc, by_group, names, total, offset = Counter(), Counter(), {}, 0, 0
    while True:
        url = ("https://data.gov.il/api/3/action/datastore_search?" + urllib.parse.urlencode(
            {"resource_id": rid, "limit": 32000, "offset": offset,
             "fields": "YeshuvKod,Yeshuv,StatisticGroupKod,StatisticGroup"}))
        d = json.load(urllib.request.urlopen(
            urllib.request.Request(url, headers=UA), timeout=120))["result"]
        for r in d["records"]:
            if r.get("YeshuvKod") is not None:
                by_loc[str(r["YeshuvKod"])] += 1
                names[str(r["YeshuvKod"])] = r.get("Yeshuv")
            by_group[f"{r.get('StatisticGroupKod')}|{r.get('StatisticGroup')}"] += 1
        total += len(d["records"]); offset += 32000
        print("crime page", total, "/", d["total"])
        if total >= d["total"] or not d["records"]:
            break
    json.dump({"total_records": total, "by_locality_code": dict(by_loc),
               "locality_names_he": names, "by_group": dict(by_group)},
              open(path, "w"), ensure_ascii=False)

def fetch_gtfs():
    path = os.path.join(CACHE, "gtfs.zip")
    if os.path.exists(path):
        print("gtfs cached"); return
    req = urllib.request.Request(
        "https://gtfs.mot.gov.il/gtfsfiles/israel-public-transportation.zip", headers=UA)
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    print("gtfs", os.path.getsize(path))

if __name__ == "__main__":
    fetch_gtfs()
    for name, q in OVERPASS.items():
        fetch_overpass(name, q); time.sleep(3)
    # MOT/CBS road accidents by municipal authority (other-open)
    datastore_all("b17b1634-c001-4d37-96c6-a661b2ecd98c", "accidents_muni.json")
    # MoEP air-quality station list (licence_id blank on data.gov.il)
    datastore_all("782cfb94-ebbd-4f41-aba2-80c298457a58", "air_stations.json")
    # Israel Police crime files 2025: datastore_search_sql is 404 on data.gov.il,
    # so page fields-only records (32k/page) and cache ONLY aggregates.
    crime_aggregate("e311b6a1-be5a-4a82-8298-f3afbee07b6b", "crime_2025_aggregate.json")
