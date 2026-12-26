"""CPI deflator and real-terms helpers (CBS consumer price index, series 120010).

The snapshot in ``sources/cpi.json`` is committed so the app and tests do not need the network.
Refresh it with ``python macro.py``. No Streamlit here.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CPI_FILE = HERE / "sources" / "cpi.json"
URL = "https://api.cbs.gov.il/index/data/price"
CPI_ID = 120010


def parse_cpi(doc: dict) -> pd.DataFrame:
    """Rows with the published month-on-month % change (needed to chain across CPI bases)."""
    rows = []
    for series in doc.get("month") or []:
        for p in series.get("date") or []:
            base = p.get("currBase") or {}
            rows.append(
                {
                    "date": pd.Timestamp(year=int(p["year"]), month=int(p["month"]), day=1),
                    "value": float(base.get("value")),
                    "pct": float(p["percent"]) if p.get("percent") is not None else None,
                }
            )
    return (
        pd.DataFrame(rows, columns=["date", "value", "pct"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def chain_cpi(df: pd.DataFrame) -> pd.DataFrame:
    """Turn monthly % changes into one continuous index across CBS base-year changes.

    The API returns levels in each period's historical base (1987, 1992, 1994 ...), so raw
    values are not comparable across decades. Chaining ``percent`` gives a continuous series,
    rescaled so the newest month matches the published current-base level.
    """
    if df.empty:
        return pd.DataFrame(columns=["date", "value"])
    out = df.sort_values("date").copy()
    pct = pd.to_numeric(out["pct"], errors="coerce")
    if pct.isna().any():
        raise ValueError("CPI series has months with no % change; refusing to chain it flat")
    growth = (1 + pct / 100).cumprod()
    anchor = float(out["value"].iloc[-1]) / float(growth.iloc[-1])
    out["value"] = growth * anchor
    return out[["date", "value"]].reset_index(drop=True)


def fetch_cpi(last: int = 420, timeout: float = 30) -> pd.DataFrame:
    """Fetch the monthly CPI, following the API's 100-row paging until the last page."""
    frames: list[pd.DataFrame] = []
    page = 1
    while True:
        r = requests.get(
            URL,
            params={
                "id": CPI_ID,
                "format": "json",
                "download": "false",
                "last": last,
                "Page": page,
                "PageSize": 100,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        doc = r.json()
        frame = parse_cpi(doc)
        if not frame.empty:
            frames.append(frame)

        paging = doc.get("paging") or {}
        last_page = int(paging.get("last_page") or page)
        if page >= last_page:
            break
        page += 1
    if not frames:
        return pd.DataFrame(columns=["date", "value"])
    out = pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date")
    return chain_cpi(out.reset_index(drop=True))


def save_cpi(df: pd.DataFrame, path: Path = CPI_FILE) -> None:
    path = Path(path)
    payload = {
        "source": "Central Bureau of Statistics (api.cbs.gov.il), consumer price index, series 120010",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": [
            {"date": d.strftime("%Y-%m-%d"), "value": float(v)}
            for d, v in zip(df["date"], df["value"], strict=False)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_cpi(path: Path = CPI_FILE) -> pd.DataFrame:
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return pd.DataFrame(columns=["date", "value"])
    rows = payload.get("rows", []) if isinstance(payload, dict) else payload
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def cpi_rows() -> int:
    return int(len(load_cpi()))


def cpi_at(cpi: pd.DataFrame, when: pd.Timestamp | str | datetime) -> float | None:
    """Latest CPI value on or before ``when`` (monthly index)."""
    if cpi is None or cpi.empty:
        return None
    t = pd.Timestamp(when)
    sub = cpi[cpi["date"].le(t)]
    if sub.empty:
        return None
    return float(sub["value"].iloc[-1])


def attach_cpi(
    df: pd.DataFrame,
    cpi: pd.DataFrame | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Add a ``cpi`` column from the most recent monthly CPI on or before each date."""
    cpi = load_cpi() if cpi is None else cpi
    out = df.copy()
    if out.empty or cpi is None or cpi.empty or date_col not in out.columns:
        out["cpi"] = pd.NA
        return out
    left = out[[date_col]].copy()
    left["_row"] = range(len(left))
    left[date_col] = pd.to_datetime(left[date_col], errors="coerce")
    left = left.sort_values(date_col)
    right = cpi[["date", "value"]].sort_values("date")
    merged = pd.merge_asof(
        left.dropna(subset=[date_col]),
        right,
        left_on=date_col,
        right_on="date",
        direction="backward",
    ).sort_values("_row")
    mapped = merged.set_index("_row")["value"]
    out["cpi"] = mapped.reindex(range(len(out))).to_numpy()
    return out


def real_terms(
    df: pd.DataFrame,
    price_col: str = "price",
    date_col: str = "date",
    cpi: pd.DataFrame | None = None,
    base_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Add ``cpi`` and ``real_<price_col>`` in constant shekels of ``base_date``.

    ``base_date`` defaults to the latest CPI month in the snapshot. Rows before the CPI
    history get NaN rather than a misleading nominal value.
    """
    cpi = load_cpi() if cpi is None else cpi
    out = attach_cpi(df, cpi, date_col=date_col)
    if cpi is None or cpi.empty:
        out[f"real_{price_col}"] = pd.NA
        return out
    base = pd.Timestamp(base_date) if base_date is not None else pd.Timestamp(cpi["date"].max())
    base_value = cpi_at(cpi, base)
    if base_value is None:
        out[f"real_{price_col}"] = pd.NA
    else:
        vals = pd.to_numeric(out[price_col], errors="coerce")
        out[f"real_{price_col}"] = (
            vals * float(base_value) / pd.to_numeric(out["cpi"], errors="coerce")
        )
    out["cpi_base_date"] = base.date().isoformat()
    return out


if __name__ == "__main__":
    frame = fetch_cpi(last=420)
    if frame.empty:
        raise SystemExit("CBS returned no CPI rows")
    save_cpi(frame)
    print(
        f"wrote {len(frame)} CPI rows, {frame['date'].min().date()} .. {frame['date'].max().date()}"
    )
