"""Urban-renewal projects by city, from mitar.co.il (CC BY 4.0), vendored in sources/mitar_cities.json.

Source: Israel Planning Administration and the Government Urban Renewal Authority, as compiled by
mitar.co.il. Not an official publication. Refresh the file from https://mitar.co.il/data/cities.json.
No Streamlit here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

PATH = Path(__file__).resolve().parent / "sources" / "mitar_cities.json"
ATTRIBUTION = "מתאר (mitar.co.il), CC BY 4.0"


def load(path: Path = PATH) -> tuple[pd.DataFrame, dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(doc["cities"])
    df["key"] = df["name"].map(normalize)
    meta = {k: doc.get(k) for k in ("generated_at", "license", "attribution", "not_official_he")}
    return df, meta


def normalize(name: str | None) -> str:
    """A key that matches the same town spelled two ways (Tax Authority vs mitar).

    Drops punctuation and spaces, treats קריית and קרית alike, and drops the suffix יפו.
    """
    if not name:
        return ""
    s = str(name).replace("קריית", "קרית").replace("יפו", "")
    return re.sub(r"[\s*\-–'\"׳״.,()]", "", s)


def join(towns: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """Towns with the mitar figures attached where the names match (the rest stay empty)."""
    cols = [
        "key",
        "units_pipeline",
        "projects_total",
        "projects_in_execution",
        "units_total",
        "median_deposit_to_approval_days",
        "url",
    ]
    keyed = towns.assign(key=towns["settlement_name"].map(normalize))
    have = [c for c in cols if c in cities.columns]
    return keyed.merge(cities[have].drop_duplicates("key"), on="key", how="left")
