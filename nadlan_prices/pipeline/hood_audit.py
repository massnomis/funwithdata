"""Audit how the Tax Authority's neighbourhoods get a polygon on the map, and why some do not.

    python -m pipeline.hood_audit                 # summary on stdout
    python -m pipeline.hood_audit --out /tmp/hoods  # also CSVs of every problem row

Reads the crawled places (data/nadlan.sqlite, or NADLAN_DB) and sources/neighbourhoods.geojson,
runs geo.neighbourhood_shapes, and sorts every neighbourhood by how it got its outline: by name,
by a looser form of the name, by its point, by a share of a split polygon, or none (a dot). For
dots it says why (town missing from the layer, no point, point outside every polygon of its town,
polygon taken). It also lists likely wrong matches: point matches whose polygon has another name,
and name matches whose point is far outside the polygon. Read-only: it writes nothing but CSVs.
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import json
import math
from pathlib import Path

import geo
import pandas as pd
from db import Store
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
HOOD_PRICES = ROOT / "history_data" / "hood_prices_1y.geojson.gz"
FAR_M = 1500


def deg_dist_m(a: Point, b) -> float:
    """Rough distance in metres from a point to a geometry (0 inside; fine at Israel's latitude)."""
    lat = math.radians(a.y)
    return a.distance(b) * 111_000 * (1 + math.cos(lat)) / 2


def audit(places: pd.DataFrame, bnd: dict) -> dict:
    feats = bnd["features"]
    shapes = [shape(f["geometry"]) for f in feats]
    tree = STRtree(shapes)
    sett = [geo.town_key(f["properties"]["settlement"]) for f in feats]
    pname = [f["properties"]["name"] for f in feats]
    found = geo.neighbourhood_shapes(places, bnd)
    by_row: dict = {}
    for s in found:
        by_row.setdefault(s.row, []).append(s)
    owner = {s.feature: s.row for s in found if s.how != "split"}
    towns_in_layer = set(sett)
    rows, wrong = [], []
    for label, r in places.iterrows():
        s = geo.town_key(r["settlement_name"])
        has_pt = pd.notna(r.get("lat")) and pd.notna(r.get("lon"))
        pt = Point(r["lon"], r["lat"]) if has_pt else None
        got = by_row.get(label, [])
        how = got[0].how if got else "none"
        reason, near_name, near_m, inside_name, taken_by, best_guess = "", "", None, "", "", ""
        if how == "none":
            same_town = [j for j in range(len(feats)) if sett[j] == s]
            if not s or s not in towns_in_layer:
                reason = "town not in polygon layer"
            elif not has_pt:
                reason = "no point and no name match"
            else:
                inside = [int(j) for j in tree.query(pt) if shapes[int(j)].contains(pt)]
                same_inside = [j for j in inside if sett[j] == s]
                if same_inside:
                    reason = "polygon of its town taken (owner has no point to split by)"
                    j = same_inside[0]
                    inside_name = pname[j]
                    who = owner.get(j)
                    taken_by = str(places.loc[who, "name"]) if who is not None else ""
                elif inside:
                    reason = "point inside another town's polygon"
                    inside_name = (
                        f"{pname[inside[0]]}, {feats[inside[0]]['properties']['settlement']}"
                    )
                else:
                    reason = "point outside every polygon of its town"
            if same_town and has_pt:
                j = min(same_town, key=lambda j: deg_dist_m(pt, shapes[j]))
                near_name, near_m = pname[j], round(deg_dist_m(pt, shapes[j]))
            if same_town:
                cand = difflib.get_close_matches(
                    geo.hood_key(r["name"]),
                    [geo.hood_key(pname[j]) for j in same_town],
                    n=1,
                    cutoff=0.6,
                )
                best_guess = cand[0] if cand else ""
        for g in got:
            d = round(deg_dist_m(pt, g.geometry)) if has_pt else None
            if g.how == "point":
                wrong.append(
                    {
                        "kind": "point match, other name",
                        "town": r["settlement_name"],
                        "nadlan_name": r["name"],
                        "polygon_name": g.polygon,
                        "similarity": round(
                            difflib.SequenceMatcher(
                                None, geo.hood_key(r["name"]), geo.hood_key(g.polygon)
                            ).ratio(),
                            2,
                        ),
                        "dist_m": d,
                        "priced": pd.notna(r.get("price")),
                    }
                )
            elif g.how in ("name", "loose name") and d is not None and d > FAR_M:
                wrong.append(
                    {
                        "kind": f"{g.how} match, point {d} m outside",
                        "town": r["settlement_name"],
                        "nadlan_name": r["name"],
                        "polygon_name": g.polygon,
                        "similarity": None,
                        "dist_m": d,
                        "priced": pd.notna(r.get("price")),
                    }
                )
        rows.append(
            {
                "id": r.get("id"),
                "town": r["settlement_name"],
                "name": r["name"],
                "how": how,
                "polygon": "; ".join(sorted({g.polygon for g in got})),
                "pieces": len(got),
                "priced": pd.notna(r.get("price")),
                "price_as_of": r.get("price_as_of"),
                "has_point": has_pt,
                "lat": r.get("lat"),
                "lon": r.get("lon"),
                "reason": reason,
                "point_inside": inside_name,
                "taken_by": taken_by,
                "nearest_same_town": near_name,
                "nearest_m": near_m,
                "close_name": best_guess,
            }
        )
    frame = pd.DataFrame(rows)
    used = {s.feature for s in found}
    unused = [i for i in range(len(feats)) if i not in used]
    split_polys = {s.feature for s in found if s.how == "split"}
    summary = {
        "nadlan_neighbourhoods": len(frame),
        "polygons": len(feats),
        "by_how": frame["how"].value_counts().to_dict(),
        "with_outline": int((frame["how"] != "none").sum()),
        "dots": int((frame["how"] == "none").sum()),
        "dot_reasons": frame.loc[frame["how"] == "none", "reason"].value_counts().to_dict(),
        "polygons_split": len(split_polys),
        "priced": int(frame["priced"].sum()),
        "unpriced": int((~frame["priced"]).sum()),
        "priced_with_outline": int((frame["priced"] & (frame["how"] != "none")).sum()),
        "suspect_wrong_matches": len(wrong),
        "polygons_unused": len(unused),
        "towns_with_unused_polygons": len({sett[i] for i in unused}),
    }
    return {
        "summary": summary,
        "rows": frame,
        "wrong": pd.DataFrame(wrong),
        "unused": pd.DataFrame(
            [
                {"town": feats[i]["properties"]["settlement"], "polygon_name": pname[i]}
                for i in unused
            ]
        ),
    }


def over_prices(path: Path = HOOD_PRICES) -> pd.DataFrame | None:
    """over.org.il's own neighbourhood medians (pipeline.hood_prices), if that file is built."""
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        doc = json.load(f)
    return pd.DataFrame([f["properties"] for f in doc["features"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    places = Store().places_table("neighborhood", "buy", "all")
    bnd = geo.load_neighbourhoods()
    res = audit(places, bnd)
    over = over_prices()
    if over is not None:
        res["summary"]["over_hoods"] = len(over)
        res["summary"]["over_hoods_with_median"] = int(over["med"].notna().sum())
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        res["rows"].to_csv(args.out / "neighbourhoods.csv", index=False)
        res["rows"][res["rows"]["how"] == "none"].to_csv(args.out / "dots.csv", index=False)
        res["wrong"].to_csv(args.out / "suspect_wrong.csv", index=False)
        res["unused"].to_csv(args.out / "unused_polygons.csv", index=False)
        print(f"CSVs in {args.out}")


if __name__ == "__main__":
    main()
