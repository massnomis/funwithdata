"""Cross-check the archive against the GovMap deal layer for one settlement.

    python -m pipeline.crosscheck_govmap "תל אביב-יפו" 5000

Matches each archive deal to a GovMap deal on (gush, parcel, deal date, amount).
Reports how many archive deals have a GovMap counterpart, how many GovMap deals have
no archive counterpart, and how many of the matched deals carry coordinates.
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from . import clean as C
from . import fetch as F
from . import govmap_deals as G


def run(govmap_name: str, code: str) -> dict:
    raw = pd.read_json(G.OUT_DIR / f"{G._safe(govmap_name)}.jsonl", lines=True, dtype=False)
    gm = pd.DataFrame(
        {
            "objectid": raw["objectid"],
            "gush": raw["gush"].astype("Int64").astype(str),
            "parcel": raw["parcel"].astype("Int64").astype(str),
            "date": pd.to_datetime(raw["deal_date"], errors="coerce").dt.normalize(),
            "amount": pd.to_numeric(raw["deal_amount"], errors="coerce").round(0),
            "lon": raw["lon"],
            "lat": raw["lat"],
        }
    )
    deals, _ = C.load(F.ARCHIVE_FILE)
    arch = deals[deals["settlement_code"].eq(code)].copy()
    arch["parcel"] = arch["chelka"]
    arch["key_date"] = arch["deal_date"].dt.normalize()
    arch["amount"] = arch["deal_amount"].round(0)

    keys = ["gush", "parcel", "amount"]
    merged = arch[["gush", "parcel", "key_date", "amount"]].merge(
        gm.rename(columns={"date": "key_date"})[
            ["gush", "parcel", "key_date", "amount", "lon", "lat"]
        ],
        on=["gush", "parcel", "key_date", "amount"],
        how="left",
    )
    matched_rows = int(merged["lon"].notna().sum())
    gm_only = gm.merge(
        arch[keys + ["key_date"]].rename(columns={"key_date": "date"}),
        on=keys + ["date"],
        how="left",
        indicator=True,
    )
    result = {
        "settlement_code": code,
        "archive_rows": int(len(arch)),
        "govmap_rows": int(len(gm)),
        "archive_rows_with_govmap_match": matched_rows,
        "archive_match_share": round(matched_rows / len(arch), 4),
        "govmap_rows_without_archive_match": int((gm_only["_merge"] == "left_only").sum()),
        "govmap_date_range": [str(gm["date"].min().date()), str(gm["date"].max().date())],
        "govmap_rows_after_2026_09": int((gm["date"] > "2026-09-17").sum()),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=2))
