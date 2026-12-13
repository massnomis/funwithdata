"""Build parcel maps for several towns in one go: parcel shapes, then deals on parcels.

    python -m pipeline.parcel_towns --top 12          # the 12 towns with the most clean sales
    python -m pipeline.parcel_towns 9000 4000 7900    # these towns, in this order

For each town this runs pipeline.parcel_shapes (resumable, about 27 calls a minute, so a
big town takes a while), then collects the nearby parcels the layer files under other
localities for any boxes walked before those were saved, and then pipeline.parcel_deals, which writes
history_data/parcels/{code}_parcels.geojson.gz and {code}_coverage.json. A town that fails
is reported and skipped, so one bad town doesn't stop the rest. Rerunning is cheap: map
boxes already fetched are not fetched again.

"Most clean sales" is all_clean_sales in history_data/localities.csv, counting only places
with a centre point, since the shape walk starts from it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import parcel_shapes as S

LOCALITIES = S.LOCALITIES


def top_towns(n: int, localities: Path = LOCALITIES) -> list[str]:
    frame = pd.read_csv(localities, dtype={"settlement_code": str})
    frame = frame[frame["lat"].notna() & frame["lon"].notna()]
    frame = frame.sort_values("all_clean_sales", ascending=False, na_position="last")
    return frame["settlement_code"].head(n).tolist()


def run(codes: list[str], crawl=S.crawl, build=None, collect=S.collect_others) -> list[dict]:
    if build is None:
        from . import parcel_deals

        build = parcel_deals.build
    results = []
    for code in codes:
        try:
            walk = crawl(code)
            if collect is not None:
                collect(code)  # other-town parcels for boxes walked by an older version
            if walk.get("stopped_at_cap"):
                print(json.dumps({"settlement_code": code, "warning": "walk hit MAX_CELLS"}))
            cov = build(code)
            row = {
                "settlement_code": code,
                "parcels_in_layer": walk.get("parcels"),
                "clean_sales": cov.get("clean_sales"),
                "clean_share_placed": cov.get("clean_share_placed"),
                "placed_by_source": cov.get("clean_sales_placed_by_source"),
                "unplaced_by_reason": cov.get("clean_sales_unplaced_by_reason"),
                "parcels_with_polygon_and_clean_sales": cov.get(
                    "parcels_with_polygon_and_clean_sales"
                ),
            }
        except Exception as exc:  # report and go on to the next town
            row = {"settlement_code": code, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        results.append(row)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("codes", nargs="*", help="settlement codes, e.g. 9000 4000")
    parser.add_argument("--top", type=int, help="the N towns with the most clean sales")
    args = parser.parse_args(argv)
    codes = list(args.codes)
    if args.top:
        codes += [c for c in top_towns(args.top) if c not in codes]
    if not codes:
        parser.error("give settlement codes or --top N")
    run(codes)


if __name__ == "__main__":
    main()
