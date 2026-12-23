"""Floor analysis for the town pages: what the floor of an apartment does to its price.

Input: the GovMap deal layer as cached by the pipeline's ``govmap_deals.py`` (one JSON
line per deal, one file per settlement). Each deal has a floor, a street and house number,
an area and an amount. Only apartments (``property_type == "דירה"``) with one recorded
floor are used. Combined floors ("ראשונה ושניה"), basements, roofs and unrecorded floors
are left out.

Two measures, both on price per m²:

* **Raw median by floor band.** Plain medians over the latest three years in the data. They mix floor with size, age and location.
* **Within-building premium.** Each sale is compared with the median price per m² of the
  other sales in the same building (street, house number) in the same year, using only
  buildings with at least three sales on at least two floors. This takes out what the
  building has in common, so it is the closer measure of the floor itself. Still
  associations, not causes: a high floor in a building may also be a larger or newer flat.

Only the rows that pass these rules are counted. Coverage depends on what GovMap returns:
the endpoint caps its totals, so very large towns may be only partly covered. The output
says how many rows each town used.

Reads GOVMAP_DIR (default: nadlan_prices/.cache/govmap). Writes data/floors.json.

Run:  GOVMAP_DIR=/path/to/.cache/govmap python3 nadlan2/tools/build_floors.py
"""

from __future__ import annotations

import json
import os
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent
REPO = SITE.parent
GOVMAP = Path(os.environ.get("GOVMAP_DIR", REPO / "nadlan_prices" / ".cache" / "govmap"))
TOWNS = SITE / "data" / "towns.json"
OUT = SITE / "data" / "floors.json"

MIN_AREA = 20
MIN_AMOUNT = 10_000
PPM_RANGE = (3_000, 200_000)
MIN_BAND_SALES = 30  # below this a band's raw median is not shown
MIN_BAND_BUILDINGS = 20  # below this a band's premium is not shown
MIN_BUILDING_SALES = 3

ORDINALS = {
    "קרקע": 0,
    "ראשונה": 1,
    "שניה": 2,
    "שנייה": 2,
    "שלישית": 3,
    "רביעית": 4,
    "חמישית": 5,
    "שישית": 6,
    "שביעית": 7,
    "שמינית": 8,
    "תשיעית": 9,
    "עשירית": 10,
    "אחת עשרה": 11,
    "שתים עשרה": 12,
    "שתיים עשרה": 12,
    "שלוש עשרה": 13,
    "שלש עשרה": 13,
    "ארבע עשרה": 14,
    "ארבעה עשר": 14,
    "חמש עשרה": 15,
    "חמישה עשר": 15,
}
BANDS = [
    ("Ground floor", 0, 0),
    ("1st and 2nd", 1, 2),
    ("3rd and 4th", 3, 4),
    ("5th and 6th", 5, 6),
    ("7th and above", 7, 999),
]
_MARKS = re.compile(r"[‎‏‪-‮]")


def floor_number(text) -> int | None:
    """The floor of a single-floor record, or None when it is combined, a basement or unknown."""
    if not text:
        return None
    t = " ".join(_MARKS.sub("", str(text)).split())
    m = re.fullmatch(r"קומה (\d{1,2})", t)
    if m:
        return int(m.group(1))
    return ORDINALS.get(t)


def band_of(n: int) -> str | None:
    for label, lo, hi in BANDS:
        if lo <= n <= hi:
            return label
    return None


def load_rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("property_type") != "דירה":
            continue
        floor = floor_number(r.get("floor"))
        area, amount = r.get("asset_area"), r.get("deal_amount")
        if floor is None or not area or not amount:
            continue
        if area < MIN_AREA or amount < MIN_AMOUNT:
            continue
        ppm = amount / area
        if not PPM_RANGE[0] <= ppm <= PPM_RANGE[1]:
            continue
        street, house = (r.get("street") or "").strip(), str(r.get("house_num") or "").strip()
        if not street or not house:
            continue
        out.append(
            {
                "date": str(r.get("deal_date") or "")[:10],
                "floor": floor,
                "ppm": ppm,
                "building": (street, house),
                "year": str(r.get("deal_date") or "")[:4],
            }
        )
    return out


RECENT_YEARS = (
    3  # the raw medians use the latest three years in the data, so prices are of one period
)


def analyse(rows: list[dict]) -> dict:
    latest = max((int(r["year"]) for r in rows if r["year"].isdigit()), default=0)
    by_band_raw = defaultdict(list)
    for r in rows:
        b = band_of(r["floor"])
        if b and r["year"].isdigit() and int(r["year"]) > latest - RECENT_YEARS:
            by_band_raw[b].append(r["ppm"])

    groups = defaultdict(list)
    for r in rows:
        groups[(r["building"], r["year"])].append(r)
    premiums = defaultdict(list)  # band -> ratios
    buildings = defaultdict(set)  # band -> building keys
    for key, g in groups.items():
        if len(g) < MIN_BUILDING_SALES or len({r["floor"] for r in g}) < 2:
            continue
        for r in g:
            b = band_of(r["floor"])
            if not b:
                continue
            # leave the sale out of its own reference, so it is compared with the others
            ref = statistics.median(o["ppm"] for o in g if o is not r)
            premiums[b].append(r["ppm"] / ref - 1)
            buildings[b].add(key)

    out = []
    for label, _, _ in BANDS:
        raw = by_band_raw.get(label, [])
        prem = premiums.get(label, [])
        nb = len(buildings.get(label, ()))
        out.append(
            {
                "band": label,
                "n": len(raw),
                "median_ppm": round(statistics.median(raw)) if len(raw) >= MIN_BAND_SALES else None,
                "premium_pct": round(statistics.median(prem) * 100, 1)
                if nb >= MIN_BAND_BUILDINGS
                else None,
                "buildings": nb if nb >= MIN_BAND_BUILDINGS else None,
            }
        )
    dates = sorted(r["date"] for r in rows if r["date"])
    return {
        "rows": len(rows),
        "from": dates[0] if dates else None,
        "to": dates[-1] if dates else None,
        "raw_years": [latest - RECENT_YEARS + 1, latest],
        "bands": out,
    }


def norm_name(name: str) -> str:
    return re.sub(r"[\s\-\"'׳״]", "", name or "")


def settlement_of(path: Path) -> str | None:
    for line in path.read_text(encoding="utf-8").splitlines()[:50]:
        try:
            s = json.loads(line).get("settlement")
        except json.JSONDecodeError:
            continue
        if s:
            return s
    return None


def main() -> None:
    towns = {
        norm_name(t["he"]): str(t["code"]) for t in json.loads(TOWNS.read_text(encoding="utf-8"))
    }
    result, skipped = {}, []
    for path in sorted(GOVMAP.glob("*.jsonl")):
        name = settlement_of(path) or path.stem
        code = towns.get(norm_name(name))
        if code is None:
            skipped.append(name)
            continue
        rows = load_rows(path)
        if len(rows) < MIN_BAND_SALES:
            skipped.append(f"{name} (only {len(rows)} usable rows)")
            continue
        result[code] = analyse(rows)
    body = {
        "source": "GovMap deal layer as served on over.org.il, read through the pipeline's govmap_deals.py.",
        "rules": {
            "property": "apartments with one recorded floor",
            "min_area_m2": MIN_AREA,
            "min_amount": MIN_AMOUNT,
            "ppm_range": list(PPM_RANGE),
            "min_band_sales": MIN_BAND_SALES,
            "min_band_buildings": MIN_BAND_BUILDINGS,
            "building": "same street and house number, same year, at least 3 sales on 2 or more floors",
        },
        "note": "Associations from declared prices. The within-building premium compares floors in the same building and year, so it removes what the building shares; it does not remove differences in size or condition inside it.",
        "towns": result,
    }
    OUT.write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"towns={len(result)} skipped={len(skipped)} {skipped[:5]} size={OUT.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
