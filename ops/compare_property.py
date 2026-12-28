#!/usr/bin/env python3
"""Compare core property summaries with the nadlan2 static towns file (B6).

Run on the PC, where core listens on 127.0.0.1:8805:

    python3 ops/compare_property.py --env-file ~/.config/funwithdata/core.env

The token is read from the environment, or from --env-file (only the
ZION_API_TOKEN / ZIONDATA_CORE_URL lines are read), and is never
printed. Nothing is written and no site is touched.

This is the property shadow compare in operator form. It is expected
to show a gap, and that gap is the finding: core serves nadlan crawl
summaries (357 settlements, ~130 priced, total-price metric) while
nadlan2's towns.json is the deal-archive product (982 towns, median
price per m2). Core summaries therefore cannot materialise the
static site's data files without changing what visitors see, so the
site keeps serving its files and only the nadlan2_service place
search can switch (shared/property.py). Exit codes: 0 core read and
validated (diff printed), 1 core could not be read or validated.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared import property as P  # noqa: E402
from shared.ziondata_client import ZiondataClient  # noqa: E402

TOWNS = ROOT / "apps" / "nadlan2" / "data" / "towns.json"
META = ROOT / "apps" / "nadlan2" / "data" / "meta.json"


def read_env_file(path: Path) -> dict:
    """ZION_API_TOKEN / ZIONDATA_CORE_URL from a private env file only."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in ("ZION_API_TOKEN", "ZIONDATA_CORE_URL"):
            found[key.strip()] = value.strip().strip('"').strip("'")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path, default=None)
    args = parser.parse_args()
    env = dict(os.environ)
    if args.env_file is not None:
        env.update(read_env_file(args.env_file))
    # The client reads its token/URL from the process environment.
    for key in ("ZION_API_TOKEN", "ZIONDATA_CORE_URL"):
        if env.get(key):
            os.environ[key] = env[key]
    env["ZIONDATA_PROPERTY_SHADOW_INTERVAL_S"] = "0"  # on-demand: always compare

    towns = json.loads(TOWNS.read_text(encoding="utf-8"))
    meta = json.loads(META.read_text(encoding="utf-8"))
    diff = P.shadow_compare_summaries(towns, meta, client=ZiondataClient(timeout_s=10), environ=env)
    if diff is None:
        print("core property summaries could not be read or validated; file still serves")
        return 1
    print(json.dumps(diff, ensure_ascii=False, indent=1, sort_keys=True))
    print(
        "note: different metrics and town sets -- core summaries cannot "
        "materialise nadlan2 data/*.json; the static site keeps its files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
