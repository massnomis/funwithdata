"""Download the sources and write data/localities.geojson.gz.

    python tools/build_data.py            # download what is missing, then build
    python tools/build_data.py --offline  # build from the cache only

Raw downloads are cached in .cache/ (not committed). Delete a file there to
fetch it again. Needs shapely, pyproj and requests (requirements-build.txt).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import shapely
from pyproj import Transformer

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import build  # noqa: E402

CACHE = HERE / ".cache"
OUT = HERE / "data" / "localities.geojson.gz"
USER_AGENT = "funwithdata-mapping-aliyah/1.0 (open-data map)"

DATASTORE = "https://data.gov.il/api/3/action/datastore_search"
CBS_LOCALITIES = "d47a54ff-87f0-44b3-b33a-f284c0c38e5a"  # localities 2023
CBS_SOCIO_LOCALITY = "7c860e04-9f8d-41c2-9f24-6249958d2081"  # clusters 2019
CBS_SOCIO_AUTHORITY = "b6dcbb4c-4102-43d2-a5a1-8e049457fe7a"  # clusters by authority

OVERPASS = (
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
BOX = "29.45,34.2,33.4,35.95"
RESIDENTIAL_BANDS = ("29.45,34.2,31.4,35.95", "31.4,34.2,32.4,35.95", "32.4,34.2,33.4,35.95")
PLACES = "city|town|village|hamlet"

QUERIES = {
    "osm_outlines.json": f"""[out:json][timeout:280][bbox:{BOX}];
( way[place~"^({PLACES}|isolated_dwelling)$"]; relation[place~"^({PLACES})$"];
  relation[boundary=administrative][admin_level~"^(8|9)$"]; );
out geom qt;""",
    # The West Bank (relation 1613659) and Gaza Strip (1473938) boundaries.
    "osm_nodes_ps.json": f"""[out:json][timeout:200];
area(id:3601613659,3601473938)->.ps;
node[place~"^({PLACES})$"](area.ps);
out qt;""",
    "osm_nodes.json": f"""[out:json][timeout:200][bbox:{BOX}];
node[place~"^({PLACES})$"];
out qt;""",
}
for i, band in enumerate(RESIDENTIAL_BANDS):
    QUERIES[f"osm_residential_{i}.json"] = f"""[out:json][timeout:280][bbox:{band}];
way[landuse=residential];
out geom qt;"""


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def datastore(session: requests.Session, resource_id: str) -> list[dict]:
    rows, offset = [], 0
    while True:
        r = session.get(
            DATASTORE,
            params={"resource_id": resource_id, "limit": 1000, "offset": offset},
            timeout=60,
        )
        r.raise_for_status()
        result = r.json()["result"]
        rows += result["records"]
        offset += 1000
        if offset >= result["total"]:
            return rows


def overpass(session: requests.Session, query: str, attempts: int = 12) -> dict:
    """Run a query, trying each mirror in turn; public mirrors are often busy."""
    for attempt in range(attempts):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = session.post(url, data={"data": query}, timeout=320)
            if r.ok:
                body = r.json()
                if "remark" not in body:
                    return body
        except (requests.RequestException, ValueError):
            pass
        print(f"  overpass busy ({url}), retrying", file=sys.stderr)
        time.sleep(20)
    raise RuntimeError("Overpass did not answer; try again later")


def wikidata(session: requests.Session, ids: list[str]) -> dict[str, dict]:
    out = {}
    ids = sorted(set(ids))
    for i in range(0, len(ids), 50):
        params = {
            "action": "wbgetentities",
            "ids": "|".join(ids[i : i + 50]),
            "props": "claims|labels",
            "languages": "en|he|ar",
            "format": "json",
            "maxlag": 5,
        }
        body = _polite_get(session, "https://www.wikidata.org/w/api.php", params)
        for qid, entity in body.get("entities", {}).items():
            if "missing" not in entity:
                out[qid] = {"claims": _slim_claims(entity), "labels": entity.get("labels", {})}
        time.sleep(1)
    return out


def _polite_get(session: requests.Session, url: str, params: dict, attempts: int = 8) -> dict:
    """GET that backs off when the server says it is busy (429, 503 or maxlag)."""
    for attempt in range(attempts):
        r = session.get(url, params=params, timeout=60)
        busy = r.status_code in (429, 503) or (r.ok and "error" in r.json())
        if not busy:
            r.raise_for_status()
            return r.json()
        wait = int(r.headers.get("Retry-After", "0") or 0) or 10 * (attempt + 1)
        print(f"  {url} busy, waiting {wait}s", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError(f"{url} kept refusing; try again later")


def _slim_claims(entity: dict) -> dict:
    claims = entity.get("claims") or {}
    return {p: claims[p] for p in ("P571", "P112") if p in claims}


def cached(name: str, fetch, offline: bool):
    path = CACHE / name
    if path.exists():
        return json.loads(path.read_text())
    if offline:
        raise SystemExit(f"{path} is missing and --offline was given")
    print(f"fetching {name}", file=sys.stderr)
    data = fetch()
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return data


def wikidata_cached(session: requests.Session, qids: set[str], offline: bool) -> dict[str, dict]:
    """Wikidata items, fetching only those the cache has not asked for yet."""
    path = CACHE / "wikidata.json"
    store = json.loads(path.read_text()) if path.exists() else {"asked": [], "entities": {}}
    missing = sorted(qids - set(store["asked"]))
    if missing and not offline:
        print(f"fetching {len(missing)} Wikidata items", file=sys.stderr)
        store["entities"] |= wikidata(session, missing)
        store["asked"] = sorted(set(store["asked"]) | set(missing))
        CACHE.mkdir(exist_ok=True)
        path.write_text(json.dumps(store, ensure_ascii=False))
    return {q: store["entities"][q] for q in qids if q in store["entities"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    args = parser.parse_args()
    session = _session()

    def get(name, fetch):
        return cached(name, fetch, args.offline)

    cbs = get("cbs_localities.json", lambda: datastore(session, CBS_LOCALITIES))
    socio_loc = get("cbs_socio_locality.json", lambda: datastore(session, CBS_SOCIO_LOCALITY))
    socio_auth = get("cbs_socio_authority.json", lambda: datastore(session, CBS_SOCIO_AUTHORITY))
    osm = {name: get(name, lambda q=q: overpass(session, q)) for name, q in QUERIES.items()}

    to_itm_t = Transformer.from_crs(4326, 2039, always_xy=True)
    to_wgs_t = Transformer.from_crs(2039, 4326, always_xy=True)

    def project(transformer):
        def apply(geom):
            return shapely.transform(
                geom, lambda xy: np.column_stack(transformer.transform(xy[:, 0], xy[:, 1]))
            )

        return apply

    to_itm, to_wgs84 = project(to_itm_t), project(to_wgs_t)

    def to_itm_xy(lon, lat):
        return to_itm_t.transform(lon, lat)

    localities = build.cbs_localities(cbs)
    build.attach_socioeconomic(localities, socio_loc, socio_auth)

    elements = list(osm["osm_outlines.json"]["elements"])
    for i in range(len(RESIDENTIAL_BANDS)):
        elements += osm[f"osm_residential_{i}.json"]["elements"]
    areas = build.outlines(elements, to_itm)
    taken = build.assign_outlines(localities, areas)

    nodes_all = osm["osm_nodes.json"]["elements"]
    nodes_ps = osm["osm_nodes_ps.json"]["elements"]
    for key, node in build.match_place_nodes(localities, nodes_all, to_itm_xy).items():
        loc = next(x for x in localities if x.key == key)
        loc.wikidata = loc.wikidata or (node.get("tags") or {}).get("wikidata", "")

    palestinian = build.palestinian_localities(nodes_ps, localities, to_itm_xy)
    build.assign_outlines(palestinian, areas, taken)
    everything = localities + palestinian

    entities = wikidata_cached(
        session, {x.wikidata for x in everything if x.wikidata}, args.offline
    )
    founders = {q for e in entities.values() for q in build.wikidata_founders(e)}
    entities |= wikidata_cached(session, founders, args.offline)
    build.attach_wikidata(everything, entities)
    build.fill_missing_outlines(everything)

    collection = build.feature_collection(everything, to_wgs84)
    _check_collection(collection)
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(collection, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(OUT)
    # Sidecar content-hash version beside the shape file, so the page
    # caption can name the exact file served (shared/shape_version.py).
    # Best-effort: a missing shared package must not fail the build; the
    # serve-time seam recomputes the hash from the bytes regardless.
    try:
        sys.path.append(str(HERE.parents[1]))
        from shared import shape_version

        shape_version.write_sidecar(OUT)
    except Exception as exc:  # noqa: BLE001 - build must not fail on this
        print(f"version sidecar not written: {exc}", file=sys.stderr)
    _report(everything)


def _check_collection(collection: dict) -> None:
    """Refuse a build whose source columns mostly vanished.

    CBS column names carry their year ("population 2023"), so a renamed
    column parses as blank everywhere and would otherwise overwrite the good
    map with a hollow one. Rates sit well above today's blanks."""
    feats = collection.get("features") or []
    if len(feats) < 1000:
        raise SystemExit(f"only {len(feats)} localities built; keeping the previous map")
    for field, max_blank in (("name", 0.05), ("population", 0.5), ("founded", 0.6)):
        blank = sum(1 for f in feats if not f["properties"].get(field)) / len(feats)
        if blank > max_blank:
            raise SystemExit(
                f"{field} is blank for {blank:.0%} of localities; keeping the previous map"
            )


def _report(localities) -> None:
    from collections import Counter

    print(f"{len(localities)} localities -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    print("outlines:", dict(Counter(x.outline_source for x in localities)))
    print("year source:", dict(Counter(x.year_source or "none" for x in localities)))
    print("regions:", dict(Counter(x.region for x in localities)))


if __name__ == "__main__":
    main()
