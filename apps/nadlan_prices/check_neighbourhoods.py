"""Data-quality check for sources/neighbourhoods.geojson.

Identity is the stable ``id`` assigned at build time
(neighbourhood_ids.py): distinct areas may share settlement+name, so a
duplicate pair is fine exactly when the ids differ. A blank settlement
is fine exactly when flagged ``settlement_unknown`` (named unknown,
never guessed). This check fails loudly on:

- missing or duplicate ``id``
- blank name; blank settlement without the settlement_unknown flag
  (or the flag on a feature that has a settlement)
- duplicate (settlement, name) pairs whose ids do not tell them apart
- duplicate exact geometry under different ids
- missing geometry, or geometry that is not Polygon/MultiPolygon

Usage:
    python3 check_neighbourhoods.py [path] [--baseline known.json]

Exit 0 = clean (or exactly the known problems in --baseline),
2 = problems found, 1 = unreadable input. Files only, no network.
The baseline is a ratchet, not an excuse: a new problem fails, and a
fixed problem also fails until it is removed from the baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = HERE / "sources" / "neighbourhoods.geojson"
DEFAULT_BASELINE = HERE / "sources" / "neighbourhoods_known_problems.json"


def check_features(features: list[dict]) -> list[str]:
    """Return one plain-words problem string per defect, sorted."""
    problems: list[str] = []
    ids: Counter = Counter()
    pairs: dict[tuple[str, str], list[str]] = {}
    geometries: dict[str, str] = {}
    for i, feat in enumerate(features):
        props = feat.get("properties") or {}
        settlement = (props.get("settlement") or "").strip()
        name = (props.get("name") or "").strip()
        fid = str(props.get("id") or "").strip()
        if not fid:
            problems.append(f"feature {i}: missing id (settlement={settlement!r}, name={name!r})")
        else:
            ids[fid] += 1
        if not name:
            problems.append(f"feature {i}: blank name (settlement={settlement!r}, name={name!r})")
        if not settlement and not props.get("settlement_unknown"):
            problems.append(
                f"feature {i}: blank settlement not flagged settlement_unknown"
                f" (settlement={settlement!r}, name={name!r})"
            )
        if settlement and props.get("settlement_unknown"):
            problems.append(
                f"feature {i}: settlement_unknown flag but settlement is {settlement!r}"
                f" (name={name!r})"
            )
        if settlement and name:
            pairs.setdefault((settlement, name), []).append(fid)
        geom = feat.get("geometry") or {}
        if geom.get("type") not in ("Polygon", "MultiPolygon") or not geom.get("coordinates"):
            problems.append(f"feature {i}: missing or non-polygon geometry ({settlement!r}, {name!r})")
            continue
        digest = hashlib.md5(json.dumps(geom, sort_keys=True).encode()).hexdigest()
        label = fid or f"{settlement}|{name}"
        if digest in geometries and geometries[digest] != label:
            problems.append(f"identical geometry under two ids: {geometries[digest]!r} and {label!r}")
        geometries.setdefault(digest, label)
    for fid, count in sorted(ids.items()):
        if count > 1:
            problems.append(f"duplicate id x{count}: {fid!r}")
    for (settlement, name), fids in sorted(pairs.items()):
        if len(fids) > 1 and len(set(fids)) < len(fids):
            problems.append(
                f"duplicate settlement+name x{len(fids)} without distinct ids:"
                f" {settlement!r} / {name!r}"
            )
    return sorted(problems)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--baseline", type=Path, default=None,
                        help="JSON list of known problem strings to ratchet against")
    args = parser.parse_args(argv)
    try:
        doc = json.loads(args.path.read_text(encoding="utf-8"))
        features = doc["features"]
    except Exception as exc:  # unreadable input is its own exit code
        print(f"cannot read {args.path}: {exc}", file=sys.stderr)
        return 1
    problems = check_features(features)
    print(f"{args.path.name}: {len(features)} features, {len(problems)} problems")
    for problem in problems:
        print(f"  PROBLEM {problem}")
    if args.baseline is not None:
        known = sorted(json.loads(args.baseline.read_text(encoding="utf-8")))
        new = [p for p in problems if p not in known]
        fixed = [p for p in known if p not in problems]
        for problem in new:
            print(f"  NEW {problem}")
        for problem in fixed:
            print(f"  FIXED (remove from baseline) {problem}")
        return 2 if (new or fixed) else 0
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
