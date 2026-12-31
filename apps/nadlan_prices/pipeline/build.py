"""Build every output the app reads, from the archive and the CBS reference.

    python -m pipeline.build            # use the cached archive and CBS file
    python -m pipeline.build --fetch    # download both again first

Writes into history_data/ (committed, small):
    localities.csv        one row per settlement code, all-time and latest-year figures
    locality_year.csv     one row per settlement code and year
    district_year.csv     the same measures by CBS district and year
    national_year.csv     the same measures for the whole country and year
    reasons.csv           home sales: how many each price rule excluded
    audit.json, audit.md  every integrity and coverage figure, recomputed here
    build_manifest.json   the input checksums and the size and checksum of each output
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import aggregate as A
from . import audit as AU
from . import clean as C
from . import fetch as F
from . import localities as L

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "history_data"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _latest_archive_manifest() -> dict:
    path = F.CACHE / "manifest.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    archive = [e for e in entries if e.get("source") == "over.org.il archive"]
    if not archive:
        raise SystemExit("No archive entry in .cache/manifest.json. Run with --fetch.")
    return archive[-1]


def _locality_names(deals: pd.DataFrame) -> pd.DataFrame:
    """The name the archive uses for each code (the most common spelling)."""
    archive_name = deals.groupby("settlement_code")["settlement"].agg(lambda s: s.mode().iat[0])
    return archive_name.rename("archive_name").reset_index()


def run(fetch: bool = False) -> dict:
    if fetch or not F.ARCHIVE_FILE.exists():
        F.fetch_archive()
    if fetch or not F.CBS_FILE.exists():
        F.fetch_cbs()
    archive_manifest = _latest_archive_manifest()

    deals, stats = C.load(F.ARCHIVE_FILE)
    cbs_records = json.loads(F.CBS_FILE.read_text(encoding="utf-8"))
    cbs = L.add_wgs84(L.table(cbs_records))
    latest = A.latest_full_year(deals)

    audit = AU.build(deals, stats, cbs, archive_manifest, latest)
    DATA.mkdir(exist_ok=True)
    (DATA / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA / "audit.md").write_text(AU.to_markdown(audit), encoding="utf-8")

    names = _locality_names(deals)
    cbs_slim = cbs[
        ["settlement_code", "name_he", "district", "subdistrict", "municipal_status", "lat", "lon"]
    ]
    cbs_slim = cbs_slim.rename(columns={"name_he": "name_cbs"})

    loc_all = A.locality_all_time(deals, latest).merge(names, on="settlement_code", how="left")
    loc_all = loc_all.merge(cbs_slim, on="settlement_code", how="left")
    loc_all["name"] = loc_all["name_cbs"].fillna(loc_all["archive_name"])
    loc_all["in_cbs"] = loc_all["name_cbs"].notna()
    loc_all = loc_all[loc_all["settlement_code"].ne("")]
    loc_all = loc_all.sort_values("all_clean_sales", ascending=False)

    loc_year = A.locality_year(deals).merge(
        names[["settlement_code", "archive_name"]], on="settlement_code", how="left"
    )
    loc_year = loc_year.merge(cbs_slim, on="settlement_code", how="left")
    loc_year["name"] = loc_year["name_cbs"].fillna(loc_year["archive_name"])
    loc_year = loc_year.drop(columns=["name_cbs"])
    loc_year = loc_year[loc_year["settlement_code"].ne("")]

    district = A.group_year(deals.assign(district=_district_for(deals, cbs)), "district")
    national = A.group_year(deals, "")
    reasons = A.reasons_table(deals)

    outputs = {
        "localities.csv": loc_all,
        "locality_year.csv": loc_year,
        "district_year.csv": district,
        "national_year.csv": national,
        "reasons.csv": reasons,
    }
    for name, frame in outputs.items():
        frame.to_csv(DATA / name, index=False, encoding="utf-8")

    manifest = {
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "inputs": {
            "archive_sha256": archive_manifest.get("sha256"),
            "archive_retrieved_at": archive_manifest.get("retrieved_at"),
            "cbs_sha256": _sha256(F.CBS_FILE),
        },
        "latest_full_year": latest,
        "outputs": {
            p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in DATA.iterdir()
            if p.is_file() and p.name != "build_manifest.json"
        },
    }
    (DATA / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "rows": stats["rows_after_dedupe"],
        "clean": int(deals["is_clean"].sum()),
        "localities": len(loc_all),
    }


def _district_for(deals: pd.DataFrame, cbs: pd.DataFrame) -> pd.Series:
    district = cbs.set_index("settlement_code")["district"]
    return deals["settlement_code"].map(district).fillna("Not in CBS").replace("", "Not in CBS")


if __name__ == "__main__":
    print(run(fetch="--fetch" in sys.argv))
