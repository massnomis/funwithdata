"""The CBS locality reference: one row per place, with its district, sub-district and point.

Codes come from the CBS "סמל יישוב", the same code the archive carries in
`settlement_code`. CBS packs the ITM east and north coordinates into one 12-digit number;
they are converted to WGS84 here so the app never needs a projection library.
"""

from __future__ import annotations

import pandas as pd

ITM = "EPSG:2039"
WGS84 = "EPSG:4326"


def parse_itm(value) -> tuple[int, int] | None:
    """174014614251 -> (174014, 614251). Anything that is not 12 digits is unusable."""
    if value in (None, ""):
        return None
    try:
        digits = str(int(float(value)))
    except (TypeError, ValueError):
        return None
    if len(digits) != 12:
        return None
    return int(digits[:6]), int(digits[6:])


def _text(record: dict, key: str) -> str:
    return str(record.get(key) or "").strip()


def table(records: list[dict]) -> pd.DataFrame:
    """One row per CBS record with a usable code. Coordinates may still be missing."""
    rows = []
    for r in records:
        code_text = _text(r, "סמל יישוב")
        if not code_text.isdigit():
            continue
        itm = parse_itm(r.get("קואורדינטות"))
        rows.append(
            {
                "settlement_code": code_text,
                "name_he": _text(r, "שם יישוב"),
                "district": _text(r, "שם מחוז"),
                "subdistrict": _text(r, "שם נפה"),
                "municipal_status": _text(r, "שם מעמד מונציפאלי"),
                "east": itm[0] if itm else None,
                "north": itm[1] if itm else None,
            }
        )
    frame = pd.DataFrame(rows)
    frame = frame.drop_duplicates("settlement_code", keep="first")
    return frame.reset_index(drop=True)


def add_wgs84(frame: pd.DataFrame) -> pd.DataFrame:
    """Add lat/lon columns converted from ITM. Rows without a point keep NaN."""
    from pyproj import Transformer

    transformer = Transformer.from_crs(ITM, WGS84, always_xy=True)
    out = frame.copy()
    has = out["east"].notna() & out["north"].notna()
    lon = pd.Series(float("nan"), index=out.index)
    lat = pd.Series(float("nan"), index=out.index)
    if has.any():
        xs, ys = transformer.transform(
            out.loc[has, "east"].astype(float), out.loc[has, "north"].astype(float)
        )
        lon.loc[has] = xs
        lat.loc[has] = ys
    out["lon"] = lon.round(6)
    out["lat"] = lat.round(6)
    return out
