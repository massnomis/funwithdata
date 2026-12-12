"""Place one settlement's clean deals on their parcel polygons and summarise each parcel.

    python -m pipeline.parcel_deals 5000     # Tel Aviv-Yafo, after pipeline.parcels 5000

Inputs
- .cache/parcels/{code}.jsonl: one line per gush/chelka, from pipeline.parcels.
  Only lines with status "ok" carry a polygon, and those are already checked to belong
  to the same settlement as the archive.
- .cache/parcel_shapes/{code}.jsonl: the town's parcels from the national parcel layer,
  from pipeline.parcel_shapes. Used for every parcel the per-parcel fetch has no polygon
  for (status "ok_layer"). Either input may be missing; at least one is needed.
- .cache/archive.csv: the deal archive, classified by pipeline.clean.

Outputs (history_data/parcels/)
- {code}_parcels.geojson.gz: one feature per parcel that has deals, with its polygon,
  the neighbourhood names the parcel record carries, and clean-sale statistics.
- {code}_coverage.json: how many clean sales were placed, and why the rest were not.

Block (gush) and parcel (chelka) numbers are compared as whole numbers, so "06111" in a
deal and "6111" in the layer are the same block.

Where to find a deal's shape, in order:
1. "ok": the per-parcel fetch (pipeline.parcels) has a polygon for it.
2. "ok_layer": the national parcel layer files the parcel under this town.
3. "ok_layer_nearby": the layer files the parcel under another locality (a neighbouring
   town, or none), but it lies in the boxes walked for this town and is the only parcel
   with that block and parcel number there.

Every deal left over gets a reason, in clean_sales_unplaced_by_reason and the gaps file:
- "no_block_number": the deal has no usable block or parcel number.
- "parcel_not_in_layer": the layer has the block near this town but not that parcel
  number, as when a block was re-divided after the sale.
- "block_not_in_layer": the layer has no parcel of that block near this town, as for land
  that isn't yet registered in parcels.
- "not_fetched": the town's walk of the layer hasn't finished, so this may still change.

Also written: {code}_gaps.json, the blocks with the most unplaced clean sales per reason.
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
from . import parcel_shapes as S
from . import parcels as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "history_data" / "parcels"


PARCEL_COLUMNS = ["gush", "chelka", "status", "geojson", "neighbourhoods", "legal_area"]


def read_parcels(code: str) -> pd.DataFrame:
    path = P.OUT_DIR / f"{code}.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=PARCEL_COLUMNS)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line the running fetch is still writing; the next run has it
    return pd.DataFrame(rows, columns=None if rows else PARCEL_COLUMNS)


PLACED = ("ok", "ok_layer", "ok_layer_nearby")


def norm_number(value) -> str:
    """A block or parcel number as a whole number in text, or "" when it isn't one."""
    text = str(value).strip() if value is not None else ""
    try:
        number = float(text)
    except ValueError:
        return ""
    if number != number or number <= 0 or number != int(number):
        return ""
    return str(int(number))


def with_layer_shapes(
    fetched: pd.DataFrame, layer: dict, nearby: dict | None = None
) -> pd.DataFrame:
    """Fill parcels that have no polygon from the per-parcel fetch with the parcel layer's.

    The layer's own-town parcels come first; `nearby` (other-locality parcels in the same
    boxes) only fills pairs that neither the fetch nor the own-town layer has.
    """
    has_shape = fetched["status"].eq("ok") & fetched["geojson"].map(lambda g: isinstance(g, str))
    keep = fetched[has_shape]
    taken = set(zip(keep["gush"], keep["chelka"], strict=True))
    extra = []
    for status, source in (("ok_layer", layer), ("ok_layer_nearby", nearby or {})):
        for (g, c), r in source.items():
            if (g, c) in taken:
                continue
            taken.add((g, c))
            extra.append(
                {
                    "gush": g,
                    "chelka": c,
                    "status": status,
                    "geojson": json.dumps(r["geometry"]),
                    "neighbourhoods": [],
                    "legal_area": r.get("legal_area"),
                }
            )
    rest = fetched[~has_shape & ~fetched.set_index(["gush", "chelka"]).index.isin(list(taken))]
    return pd.concat([keep, pd.DataFrame(extra, columns=PARCEL_COLUMNS), rest], ignore_index=True)


def gap_reason(row, layer_blocks: set, complete: bool) -> str:
    if not row["gush"] or not row["chelka"]:
        return "no_block_number"
    if not complete:
        return "not_fetched"
    return "parcel_not_in_layer" if row["gush"] in layer_blocks else "block_not_in_layer"


def _centroid(geojson: str) -> tuple[float, float, object]:
    geom = shape(json.loads(geojson))
    c = geom.representative_point()
    return c.x, c.y, geom


def build(code: str) -> dict:
    deals, _ = C.load(F.ARCHIVE_FILE)
    local = deals[deals["settlement_code"].eq(code)].copy()
    local["gush"] = local["gush"].map(norm_number)
    local["chelka"] = local["chelka"].map(norm_number)

    parcels = read_parcels(code)
    if len(parcels):
        parcels["gush"] = parcels["gush"].map(norm_number)
        parcels["chelka"] = parcels["chelka"].map(norm_number)
    fetched = parcels.drop_duplicates(["gush", "chelka"], keep="last")
    own = S.shapes_by_parcel(code)
    nearby = S.others_by_parcel(code)
    fetched = with_layer_shapes(fetched, own, nearby)
    layer_blocks = {g for g, _ in own} | {g for g, _ in nearby}
    # "ok" means the register matched the settlement; a polygon is still needed to place a deal.
    shaped = fetched["status"].isin(PLACED)
    ok = fetched[shaped & fetched["geojson"].map(lambda g: isinstance(g, str))].copy()
    fetched = fetched.assign(
        status=fetched["status"].where(
            ~shaped | fetched["geojson"].map(lambda g: isinstance(g, str)),
            "no_geometry",
        )
    )

    # Placement reasons for every deal in the settlement, in the order they apply.
    local = local.merge(
        fetched[["gush", "chelka", "status"]].rename(columns={"status": "parcel_status"}),
        on=["gush", "chelka"],
        how="left",
    )
    layer_complete = S.crawl_complete(code)
    local["parcel_status"] = local["parcel_status"].fillna(
        "no_shape" if layer_complete else "not_fetched"
    )
    local["placed"] = local["parcel_status"].isin(PLACED)
    local["gap_reason"] = ""
    unplaced = ~local["placed"]
    if unplaced.any():
        local.loc[unplaced, "gap_reason"] = local[unplaced].apply(
            gap_reason, axis=1, layer_blocks=layer_blocks, complete=layer_complete
        )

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
            "neighbourhoods": "; ".join(
                r.neighbourhoods if isinstance(r.neighbourhoods, list) else []
            ),
            "legal_area_m2": None if pd.isna(r.legal_area) else round(float(r.legal_area)),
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
    clean_gaps = local[local["is_clean"] & ~local["placed"]]
    gaps = {
        reason: [
            {"gush": g, "clean_sales": int(n)}
            for g, n in group["gush"].replace("", "(none)").value_counts().head(15).items()
        ]
        for reason, group in clean_gaps.groupby("gap_reason")
    }
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / f"{code}_gaps.json").write_text(
        json.dumps(
            {"settlement_code": code, "top_blocks_by_reason": gaps}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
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
        "parcels_with_polygon_from_layer": int(ok["status"].eq("ok_layer").sum()),
        "parcels_with_polygon_from_nearby": int(ok["status"].eq("ok_layer_nearby").sum()),
        "clean_sales_placed_by_source": {
            str(k): int(v) for k, v in clean_placed["parcel_status"].value_counts().items()
        },
        "clean_sales_unplaced_by_reason": {
            str(k): int(v) for k, v in clean_gaps["gap_reason"].value_counts().items()
        },
        "nearby_parcels_checked": bool(S.others_complete(code)),
        "parcels_with_polygon_and_clean_sales": int(len(per_parcel)),
        "parcels_with_neighbourhood_name": int(
            (ok["neighbourhoods"].map(lambda v: bool(v) if isinstance(v, list) else False)).sum()
        ),
        "deal_rows_by_parcel_status": {str(k): int(v) for k, v in reasons.items()},
        "layer_crawl_complete": layer_complete,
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
