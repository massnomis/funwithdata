#!/usr/bin/env python3
"""Compare the supermarket areas file with ziondata-core's towns layer.

Run on the PC, where core listens on 127.0.0.1:8805:

    ZION_API_TOKEN=... python3 ops/compare_towns.py
    python3 ops/compare_towns.py --env-file /mnt/d/ziondata-core/.env

The token is read from the environment, or from --env-file (only the
ZION_API_TOKEN / ZIONDATA_CORE_URL lines are read), and is never printed.
Nothing is written and no site is touched; this is the report behind
ZIONDATA_TOWNS_SOURCE=shadow, in a form an operator can run on demand.

Exit codes: 0 core covers every referenced area with no name differences,
2 core differs in a way a person should see (missing referenced areas or
name differences; extra unreferenced core areas and centroid movement are
reported but do not fail), 1 core could not be read or validated.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared import towns as T  # noqa: E402
from shared.ziondata_client import ZiondataClient  # noqa: E402

AREAS = ROOT / "apps" / "supermarkets" / "assets" / "areas.geojson"
TOWN_AREAS = ROOT / "apps" / "supermarkets" / "assets" / "town_areas.json"
MAPPING = ROOT / "apps" / "mapping_aliyah" / "data" / "localities.geojson.gz"


def read_env_file(path: Path) -> dict:
    """ZION_API_TOKEN / ZIONDATA_CORE_URL from a private env file.

    Only those two keys are read, so pointing this at core's .env does not
    pull its database passwords into this process's environment.
    """
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in ("ZION_API_TOKEN", "ZIONDATA_CORE_URL"):
            found[key.strip()] = value.strip().strip('"').strip("'")
    return found


def _sizes(doc: dict) -> tuple[int, int]:
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    return len(raw), len(gzip.compress(raw))


def compare(client, areas_path: Path, town_areas_path: Path, mapping_path: Path | None) -> dict:
    file_doc = json.loads(areas_path.read_text(encoding="utf-8"))
    required = T.required_ids_from_town_areas(town_areas_path)
    if not required:
        raise T.TownsValidationError(f"no referenced area ids in {town_areas_path}")
    towns_result = client.towns(limit=T.TOWNS_LIMIT)
    geo_result = client.geojson("cities")
    summary = T.compare_areas(file_doc, required, towns_result, geo_result)
    # What core mode would actually serve, fill included, and its weight
    # next to the file's: core boundaries are unsimplified, so this is the
    # phone-payload cost of the migration, stated plainly.
    served_doc, report = T.transform_areas(towns_result, geo_result, required, file_doc)
    summary["served"] = report
    summary["bytes"] = {
        "file": _sizes(file_doc),
        "core_served": _sizes(served_doc),
    }
    if mapping_path is not None and mapping_path.is_file():
        with gzip.open(mapping_path, "rt", encoding="utf-8") as f:
            collection = json.load(f)
        towns_rows = (getattr(towns_result, "payload", towns_result) or {}).get("towns") or []
        summary["mapping"] = T.mapping_diff(collection, towns_rows)
    return summary


def print_report(summary: dict) -> None:
    served = summary["served"]
    print(
        f"areas file: {summary['file_features']} features, "
        f"{summary['required']} referenced by town_areas"
    )
    print(
        f"core: {summary['core_towns']} towns, {summary['core_features']} boundaries; "
        f"core mode would serve {served['served']} areas "
        f"({served['from_core']} from core, filled from file: "
        f"{', '.join(served['filled_from_file']) or 'none'})"
    )
    print(f"missing from core: {', '.join(summary['missing_from_core']) or 'none'}")
    print(
        f"extra in core (filtered out, not referenced): "
        f"{len(summary['extra_in_core'])} {', '.join(summary['extra_in_core'])}"
    )
    for key, diffs in summary["name_diffs"].items():
        print(f"{key} differences: {len(diffs)}")
        for diff in diffs[:10]:
            print(f"  {diff['area_id']}: file={diff['file']!r} core={diff['core']!r}")
    centroid = summary["centroid_km"]
    print(
        f"centroid move vs file lat/lon: median {centroid['median']} km, "
        f"p90 {centroid['p90']} km, max {centroid['max']} km; worst: "
        + ", ".join(f"{w['area_id']} {w['km']} km" for w in centroid["worst"])
    )
    print(
        f"vertices: file {summary['vertices']['file']}, "
        f"core filtered {summary['vertices']['core_filtered']}"
    )
    for label, (raw, gz) in summary["bytes"].items():
        print(f"{label}: {raw / 1e6:.2f} MB raw, {gz / 1e6:.2f} MB gzip")
    mapping = summary.get("mapping")
    if mapping:
        print(
            f"mapping aliyah: {mapping['localities']} localities, "
            f"{mapping['matched']} of {mapping['core_towns']} core towns matched by "
            f"name, {len(mapping['ambiguous'])} ambiguous, "
            f"{len(mapping['unmatched'])} unmatched (file stays served)"
        )
        for entry in mapping["unmatched"][:15]:
            print(f"  unmatched r{entry['osm_id']}: {entry['name_he']} / {entry['name_en']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--areas", type=Path, default=AREAS)
    parser.add_argument("--town-areas", type=Path, default=TOWN_AREAS)
    parser.add_argument(
        "--mapping",
        type=Path,
        default=MAPPING,
        help="Mapping Aliyah localities file; pass '' via --no-mapping to skip",
    )
    parser.add_argument("--no-mapping", action="store_true")
    parser.add_argument("--env-file", type=Path, help="private env file with ZION_API_TOKEN")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)

    env = {}
    if args.env_file:
        try:
            env = read_env_file(args.env_file)
        except OSError as err:
            print(f"cannot read env file: {err}", file=sys.stderr)
            return 1
    token = os.environ.get("ZION_API_TOKEN") or env.get("ZION_API_TOKEN") or None
    base_url = os.environ.get("ZIONDATA_CORE_URL") or env.get("ZIONDATA_CORE_URL") or None
    client = ZiondataClient(base_url, token=token, timeout_s=30.0)
    try:
        summary = compare(
            client, args.areas, args.town_areas, None if args.no_mapping else args.mapping
        )
    except Exception as err:
        print(f"compare failed: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=list))
    else:
        print_report(summary)
    name_diffs = sum(len(v) for v in summary["name_diffs"].values())
    return 2 if summary["missing_from_core"] or name_diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
