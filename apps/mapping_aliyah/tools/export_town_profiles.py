"""Export static/town_profiles.json for the public ziondata MCP.

Smallest static JSON export of Mapping Aliyah town profiles: one compact
record per locality (names, founding, type, population, district,
elevation, Census 2022 card fields) built from the same committed data
the map serves (data/localities.geojson.gz + data/cbs_town_info.json).
Served by Streamlit static serving at /app/static/town_profiles.json,
like freshness.json. Regenerate after a data rebuild:

    python3 tools/export_town_profiles.py

Guardrails: no geometry, no colour, and no religion/movement fields —
those stay card/compare-only on the site, never a bulk profile field.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GEOJSON = HERE / "data" / "localities.geojson.gz"
TOWN_INFO = HERE / "data" / "cbs_town_info.json"
OUT = HERE / "static" / "town_profiles.json"

PROFILE_FIELDS = (
    "key", "name", "name_he", "name_ar", "region", "founded",
    "founded_text", "year_source", "era", "type", "family",
    "population", "population_source", "socio_cluster", "socio_source",
    "local_authority", "wikidata",
)


def build(geojson_path: Path = GEOJSON, town_info_path: Path = TOWN_INFO) -> dict:
    with gzip.open(geojson_path, "rt", encoding="utf-8") as f:
        collection = json.load(f)
    info = json.loads(town_info_path.read_text(encoding="utf-8"))
    towns_info = info.get("towns") or {}
    towns = []
    for feature in collection.get("features") or []:
        props = feature.get("properties") or {}
        row = {k: props[k] for k in PROFILE_FIELDS
               if props.get(k) not in (None, "")}
        key = str(props.get("key") or "")
        if key.startswith("cbs-") and key[4:].isdigit():
            row["cbs_code"] = int(key[4:])
            extra = towns_info.get(key[4:]) or {}
            for field in ("district_he", "subdistrict_he", "elevation_m"):
                if extra.get(field) is not None:
                    row[field] = extra[field]
            if isinstance(extra.get("census_2022"), dict):
                row["census_2022"] = extra["census_2022"]
        towns.append(row)
    towns.sort(key=lambda r: (r.get("name") or "").lower())
    return {
        "meta": {
            "what": "Mapping Aliyah town profiles (static export for "
                    "the ziondata MCP)",
            "count": len(towns),
            "sources": (info.get("meta") or {}).get("sources"),
            "national_census_2022":
                (info.get("meta") or {}).get("national_census_2022"),
            "note": "Founding/population/type from the map's committed "
                    "locality data; district/elevation/Census 2022 from "
                    "CBS via data.gov.il. No geometry; religion and "
                    "movement are card/compare-only on the site and are "
                    "not exported.",
            "site": "https://mappingaliya.ziondata.link/",
        },
        "towns": towns,
    }


def main() -> None:
    payload = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")), encoding="utf-8")
    tmp.replace(OUT)
    print(f"wrote {OUT} ({payload['meta']['count']} towns, "
          f"{OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
