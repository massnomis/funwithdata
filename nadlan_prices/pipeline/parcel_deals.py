"""Place one settlement's clean deals on their parcel polygons and summarise each parcel.

    python -m pipeline.parcel_deals 5000     # Tel Aviv-Yafo, after pipeline.parcels 5000

Inputs
- .cache/parcels/{code}.jsonl: one line per gush/chelka, from pipeline.parcels.
  Only lines with status "ok" carry a polygon, and those are already checked to belong
  to the same settlement as the archive.
- .cache/archive.csv: the deal archive, classified by pipeline.clean.

Outputs (history_data/parcels/)
- {code}_parcels.geojson.gz: one feature per parcel that has deals, with its polygon,
  the neighbourhood names the parcel record carries, and clean-sale statistics.
- {code}_coverage.json: how many clean sales were placed, and why the rest were not.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pandas as pd
from shapely.geometry import shape

from . import aggregate as A
from . import clean as C
from . import fetch as F
from . import parcels as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "history_data" / "parcels"


def read_parcels(code: str) -> pd.DataFrame:
    path = P.OUT_DIR / f"{code}.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line the running fetch is still writing; the next run has it
    return pd.DataFrame(rows)


def _centroid(geojson: str) -> tuple[float, float, object]:
    geom = shape(json.loads(geojson))
    c = geom.representative_point()
    return c.x, c.y, geom


def build(code: str) -> dict:
    deals, _ = C.load(F.ARCHIVE_FILE)
    local = deals[deals["settlement_code"].eq(code)].copy()
    local["gush"] = local["gush"].astype(str)
    local["chelka"] = local["chelka"].astype(str)

    parcels = read_parcels(code)
    fetched = parcels.drop_duplicates(["gush", "chelka"], keep="last")
    # "ok" means the register matched the settlement; a polygon is still needed to place a deal.
    ok = fetched[
        fetched["status"].eq("ok") & fetched["geojson"].map(lambda g: isinstance(g, str))
    ].copy()
    fetched = fetched.assign(
        status=fetched["status"].where(
            fetched["status"].ne("ok") | fetched["geojson"].map(lambda g: isinstance(g, str)),
            "no_geometry",
        )
    )

    # Placement reasons for every deal in the settlement, in the order they apply.
    local = local.merge(
        fetched[["gush", "chelka", "status"]].rename(columns={"status": "parcel_status"}),
        on=["gush", "chelka"],
        how="left",
    )
    local["parcel_status"] = local["parcel_status"].fillna("not_fetched")
    local["placed"] = local["parcel_status"].eq("ok")

    clean_placed = local[local["is_clean"] & local["placed"]]
    per_parcel = (
        clean_placed.groupby(["gush", "chelka"])
        .agg(
            clean_sales=("ppm", "size"),
            median_ppm_nis=("ppm", "median"),
            median_price_nis=("deal_amount", "median"),
            first_year=("deal_year", "min"),
            last_year=("deal_year", "max"),
        )
        .reset_index()
    )
    latest = A.latest_full_year(deals)
    recent = (
        clean_placed[clean_placed["deal_year"].eq(latest)]
        .groupby(["gush", "chelka"])
        .agg(**{f"clean_{latest}": ("ppm", "size"), f"median_ppm_{latest}_nis": ("ppm", "median")})
        .reset_index()
    )
    per_parcel = per_parcel.merge(recent, on=["gush", "chelka"], how="left")
    per_parcel = per_parcel.merge(ok, on=["gush", "chelka"], how="inner")

    features = []
    for r in per_parcel.itertuples(index=False):
        lon, lat, geom = _centroid(r.geojson)
        props = {
            "gush": r.gush,
            "chelka": r.chelka,
            "neighbourhoods": "; ".join(r.neighbourhoods or []),
            "legal_area_m2": r.legal_area,
            "clean_sales": int(r.clean_sales),
            "median_ppm_nis": round(float(r.median_ppm_nis)),
            "median_price_nis": round(float(r.median_price_nis)),
            "first_year": int(r.first_year),
            "last_year": int(r.last_year),
            "lon": round(lon, 6),
            "lat": round(lat, 6),
        }
        extra_year = f"clean_{latest}"
        if pd.notna(getattr(r, extra_year.replace(" ", "_"), None)):
            props[extra_year] = int(getattr(r, extra_year))
            props[f"median_ppm_{latest}_nis"] = round(float(getattr(r, f"median_ppm_{latest}_nis")))
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": json.loads(r.geojson),
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / f"{code}_parcels.geojson.gz", "wt", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False)

    reasons = local["parcel_status"].value_counts().to_dict()
    clean_all = int(local["is_clean"].sum())
    clean_placed_n = int(clean_placed.shape[0])
    coverage = {
        "settlement_code": code,
        "archive_rows": int(len(local)),
        "clean_sales": clean_all,
        "clean_sales_placed_on_parcel": clean_placed_n,
        "clean_share_placed": round(clean_placed_n / clean_all, 4) if clean_all else None,
        "parcels_in_archive": int(local[["gush", "chelka"]].drop_duplicates().shape[0]),
        "parcels_with_polygon": int(len(ok)),
        "parcels_with_polygon_and_clean_sales": int(len(per_parcel)),
        "parcels_with_neighbourhood_name": int(
            (ok["neighbourhoods"].map(lambda v: bool(v) if isinstance(v, list) else False)).sum()
        ),
        "deal_rows_by_parcel_status": {str(k): int(v) for k, v in reasons.items()},
        "latest_full_year": latest,
    }
    (OUT / f"{code}_coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return coverage


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m pipeline.parcel_deals <settlement_code>")
    print(json.dumps(build(sys.argv[1]), ensure_ascii=False, indent=2))
