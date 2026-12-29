#!/usr/bin/env python3
"""Report whether the sites' town/area outlines agree with each other.

Town shapes reach the sites by more than one path (ziondata-core's towns
layer, the supermarkets areas file, nadlan2's exported town shapes, the
property-prices source files), and the paths can drift apart silently: one
site draws a boundary another site has already replaced. This script
fingerprints every known shape source — feature count, id scheme, and a
stable hash of each feature's id + geometry — and compares the sources
that share an id scheme, feature by feature, in plain words.

It reads files only. It never calls a live API: to check core against the
file, export core's document first (or run ops/compare_towns.py on the PC,
which checks names/coverage against live core) and pass the export with
``--source core-towns=path.geojson:area_id``.

Sources with different id schemes (OSM relation ids vs CBS town codes vs
names) cannot be compared feature-by-feature honestly, so they are
reported side by side with their fingerprints and marked not comparable,
never silently treated as matching.

Exit codes: 0 every comparable pair agrees and no source is malformed,
2 a mismatch a person should see, 1 a source could not be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name -> (path relative to repo root, layer, id property). Two sources are
# comparable only when layer AND id property match: town outlines are never
# compared with neighbourhood outlines, and OSM ids never with CBS codes.
# An id property may be composite, "settlement+name", when one field alone
# is not unique (neighbourhood names repeat across towns).
KNOWN_SOURCES = {
    "supermarkets-areas": ("apps/supermarkets/assets/areas.geojson", "towns", "area_id"),
    "nadlan2-towns": ("apps/nadlan2/data/town_shapes.geojson", "towns", "code"),
    "nadlan2-hoods": ("apps/nadlan2/data/hoods.geojson", "hoods", "id"),
    "nadlan-prices-towns": ("apps/nadlan_prices/sources/municipalities.geojson", "towns", "name"),
    "nadlan-prices-hoods": (
        "apps/nadlan_prices/sources/neighbourhoods.geojson", "hoods", "settlement+name",
    ),
}


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def geometry_hash(geometry) -> str:
    """Stable short hash of one geometry; coordinate order matters."""
    return hashlib.sha256(_canonical(geometry).encode("utf-8")).hexdigest()[:16]


@dataclass
class Source:
    name: str
    path: Path
    id_property: str
    layer: str = "towns"
    features: dict = field(default_factory=dict)  # id -> geometry hash
    problems: list = field(default_factory=list)

    @property
    def fingerprint(self) -> str:
        joined = "\n".join(f"{fid}:{h}" for fid, h in sorted(self.features.items()))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def load_source(name: str, path: Path, id_property: str, layer: str = "towns") -> Source:
    src = Source(name=name, path=path, id_property=id_property, layer=layer)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        src.problems.append(f"could not be read ({err})")
        return src
    features = doc.get("features") if isinstance(doc, dict) else None
    if not isinstance(features, list) or not features:
        src.problems.append("no features found")
        return src
    for i, feature in enumerate(features):
        props = feature.get("properties") or {}
        parts = [props.get(k) for k in id_property.split("+")]
        fid = None if any(v is None or str(v) == "" for v in parts) else "+".join(map(str, parts))
        if fid is None:
            src.problems.append(f"feature {i} has no {id_property}")
            continue
        fid = str(fid)
        if fid in src.features:
            src.problems.append(f"duplicate {id_property} {fid}")
            continue
        geometry = feature.get("geometry")
        if not geometry or not geometry.get("coordinates"):
            src.problems.append(f"{fid} has no geometry")
            continue
        src.features[fid] = geometry_hash(geometry)
    return src


def compare(a: Source, b: Source) -> list[str]:
    """Plain-words differences between two sources sharing an id scheme."""
    if a.layer != b.layer or a.id_property != b.id_property:
        return [
            f"{a.name} ({a.layer}, ids: {a.id_property}) and {b.name} "
            f"({b.layer}, ids: {b.id_property}) are not the same layer in the "
            "same id scheme, so their outlines cannot be compared feature by feature."
        ]
    diffs = []
    only_a = sorted(set(a.features) - set(b.features))
    only_b = sorted(set(b.features) - set(a.features))
    changed = sorted(
        fid for fid in set(a.features) & set(b.features) if a.features[fid] != b.features[fid]
    )
    if only_a:
        diffs.append(f"{len(only_a)} ids only in {a.name}: {', '.join(only_a[:10])}"
                     + (" …" if len(only_a) > 10 else ""))
    if only_b:
        diffs.append(f"{len(only_b)} ids only in {b.name}: {', '.join(only_b[:10])}"
                     + (" …" if len(only_b) > 10 else ""))
    if changed:
        diffs.append(
            f"{len(changed)} outlines differ between {a.name} and {b.name}: "
            f"{', '.join(changed[:10])}" + (" …" if len(changed) > 10 else "")
        )
    return diffs


def report(sources: list[Source]) -> tuple[str, int]:
    lines = []
    unreadable = False
    mismatch = False
    for src in sources:
        if src.problems and not src.features:
            unreadable = True
            lines.append(f"{src.name}: UNREADABLE — {'; '.join(src.problems)}")
            continue
        lines.append(
            f"{src.name}: {len(src.features)} {src.layer} outlines, ids by {src.id_property}, "
            f"fingerprint {src.fingerprint}"
        )
        for problem in src.problems[:10]:
            mismatch = True
            lines.append(f"  problem: {problem}")
        if len(src.problems) > 10:
            mismatch = True
            lines.append(f"  problem: … and {len(src.problems) - 10} more")
    readable = [s for s in sources if s.features]
    for i, a in enumerate(readable):
        for b in readable[i + 1:]:
            if a.layer != b.layer or a.id_property != b.id_property:
                continue  # noted once below, not a mismatch
            diffs = compare(a, b)
            if diffs:
                mismatch = True
                lines.append(f"MISMATCH {a.name} vs {b.name}:")
                lines.extend(f"  {d}" for d in diffs)
            else:
                lines.append(f"OK {a.name} and {b.name} agree outline for outline.")
    schemes = {(s.layer, s.id_property) for s in readable}
    if len(schemes) > 1:
        lines.append(
            "Note: sources span layers/id schemes ("
            + ", ".join(f"{layer}/{ids}" for layer, ids in sorted(schemes))
            + "); pairs that differ are listed for their fingerprints only "
            "and were not compared outline by outline."
        )
    if unreadable:
        lines.append("Result: a shape source could not be read.")
        return "\n".join(lines), 1
    if mismatch:
        lines.append("Result: shape sources disagree — see MISMATCH/problem lines above.")
        return "\n".join(lines), 2
    lines.append("Result: every comparable shape source agrees.")
    return "\n".join(lines), 0


def parse_source_arg(raw: str) -> tuple[str, Path, str]:
    # name=path:id_property
    name, sep, rest = raw.partition("=")
    path, sep2, id_property = rest.rpartition(":")
    if not sep or not sep2 or not name or not path or not id_property:
        raise argparse.ArgumentTypeError(
            f"--source expects name=path:id_property, got {raw!r}"
        )
    return name, Path(path), id_property


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, default=ROOT,
        help="repo root the known source paths are relative to",
    )
    parser.add_argument(
        "--source", action="append", type=parse_source_arg, default=[],
        metavar="NAME=PATH:ID_PROPERTY",
        help="extra shape source to fingerprint/compare (repeatable)",
    )
    parser.add_argument(
        "--only-extra", action="store_true",
        help="skip the known in-repo sources, check only --source entries",
    )
    args = parser.parse_args(argv)
    sources = []
    if not args.only_extra:
        for name, (rel, layer, id_property) in KNOWN_SOURCES.items():
            sources.append(load_source(name, args.root / rel, id_property, layer))
    for name, path, id_property in args.source:
        sources.append(load_source(name, path, id_property))
    text, code = report(sources)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
