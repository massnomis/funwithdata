"""Official price indices from the Central Bureau of Statistics (api.cbs.gov.il), no key needed.

These are *indices* (how prices move), not shekel prices. No Streamlit here.
"""

from __future__ import annotations

import pandas as pd
import requests

URL = "https://api.cbs.gov.il/index/data/price"
REGIONS = {
    40010: "Israel",
    60000: "Jerusalem",
    60100: "North",
    60200: "Haifa",
    60300: "Center",
    60400: "Tel Aviv",
    60500: "South",
}


def parse(doc: dict) -> pd.DataFrame:
    """Monthly index rows from a CBS response: region, date, index value, monthly % change."""
    rows = []
    for series in doc.get("month") or []:
        code = series.get("code")
        for p in series.get("date") or []:
            base = p.get("currBase") or {}
            rows.append(
                {
                    "region": REGIONS.get(code, str(code)),
                    "date": pd.Timestamp(year=p["year"], month=p["month"], day=1),
                    "index": base.get("value"),
                    "month_pct": p.get("percent"),
                    "year_pct": p.get("percentYear"),
                }
            )
    return pd.DataFrame(rows, columns=["region", "date", "index", "month_pct", "year_pct"])


def fetch(last: int = 120, timeout: float = 30) -> pd.DataFrame:
    ids = ",".join(str(c) for c in REGIONS)
    r = requests.get(
        URL,
        params={"id": ids, "format": "json", "download": "false", "last": last},
        timeout=timeout,
    )
    r.raise_for_status()
    return parse(r.json())


def rebase(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Each region's index as 100 at ``start`` so regions on different bases compare."""
    out = df[df["date"] >= start].copy()
    first = out.sort_values("date").groupby("region")["index"].transform("first")
    out["rebased"] = out["index"] / first * 100
    return out
