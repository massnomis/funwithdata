"""Read-only queries against the deal database, using the same business rules as the pipeline.

Whole-unit residential sales only (``full_share`` and ``apartments`` from the pipeline's
``deals.py``), so the API agrees with the static site. Every query takes parameters; no user
text is put into SQL. The database is opened with ``mode=ro``.
"""

from __future__ import annotations

import sqlite3
import sys

import pandas as pd

from .config import Settings

COLS = "date, amount, nature, area_sqm, rooms, year_built, portion_fraction, price_per_sqm_normalized AS ppm"


def _like(text: str) -> str:
    esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


def _clean_rooms(v):
    return None if v is None or pd.isna(v) or v <= 0 else round(float(v), 1)


def _clean_year(v):
    return None if v is None or pd.isna(v) or v <= 0 else int(v)


def _row(r) -> dict:
    return {
        "date": str(r.date)[:10],
        "price": None if pd.isna(r.amount) else int(round(r.amount)),
        "area": None if pd.isna(r.area_sqm) else round(float(r.area_sqm), 1),
        "rooms": _clean_rooms(r.rooms),
        "built": _clean_year(r.year_built),
        "ppm": None if pd.isna(r.ppm) else int(round(r.ppm)),
        "parcel": _parcel(r.gush, r.helka),
    }


def _parcel(gush, helka) -> str | None:
    g = "" if pd.isna(gush) else str(gush).strip()
    h = "" if pd.isna(helka) else str(helka).strip()
    return f"{g}-{h}" if g and h else None


class Store:
    """Opens a read-only connection per call, so a failed request never leaves one open."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.db_path
        self._rules = None

    @property
    def available(self) -> bool:
        return self.path.exists()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def _apartments(self):
        if self._rules is None:
            sys.path.insert(0, str(self.settings.prices_dir))
            from deals import apartments, full_share  # the pipeline's own rules

            self._rules = (apartments, full_share)
        return self._rules

    def _whole_units(self, df: pd.DataFrame) -> pd.DataFrame:
        apartments, full_share = self._apartments()
        return apartments(df[full_share(df["portion_fraction"])])

    def deals_through(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(date) FROM deals").fetchone()
        return str(row[0])[:10] if row and row[0] else None

    def parcel_sales(
        self, code: int, gush: str, helka: str, limit: int = 200
    ) -> tuple[int, list[dict]]:
        """(all matching sales, the newest ``limit`` of them as rows)."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"SELECT {COLS}, addresses, gush, helka FROM deals "
                "WHERE settlement_code = ? AND TRIM(CAST(gush AS TEXT)) = ? AND TRIM(CAST(helka AS TEXT)) = ? "
                "AND area_sqm > 0 AND amount > 0 ORDER BY date DESC",
                conn,
                params=[str(code), gush, helka],
            )
        df = self._whole_units(df)
        return len(df), [_row(r) for r in df.head(limit).itertuples(index=False)]

    def comps(
        self,
        code: int,
        since: str,
        area_lo: float,
        area_hi: float,
        rooms: float | None,
        built: int | None,
        limit: int = 200,
    ) -> dict:
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"SELECT {COLS}, gush, helka FROM deals WHERE settlement_code = ? AND date >= ? "
                "AND area_sqm BETWEEN ? AND ? AND amount > 0",
                conn,
                params=[str(code), since, area_lo, area_hi],
            )
        df = self._whole_units(df)
        if rooms is not None:
            df = df[(df["rooms"] - rooms).abs() <= 0.5]
        if built is not None:
            df = df[(df["year_built"] - built).abs() <= 10]
        df = df.sort_values("date", ascending=False)
        ppm = df["ppm"].dropna()
        return {
            "total": int(len(df)),
            "median_ppm": None if ppm.empty else int(round(ppm.median())),
            "rows": [_row(r) for r in df.head(limit).itertuples(index=False)],
        }

    def search_places(self, text: str, limit: int = 20) -> list[dict]:
        pat = _like(text)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT kind, id, name, settlement_id, settlement_name, lat, lon FROM places "
                "WHERE name LIKE ? ESCAPE '\\' OR settlement_name LIKE ? ESCAPE '\\' "
                "ORDER BY (kind = 'settlement') DESC, name LIMIT ?",
                (pat, pat, limit),
            ).fetchall()
        return [
            {"kind": k, "id": i, "name": n, "town_code": s, "town": sn, "lat": la, "lon": lo}
            for k, i, n, s, sn, la, lo in rows
        ]

    def search_addresses(self, code: int, text: str, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"SELECT {COLS}, addresses, gush, helka FROM deals WHERE settlement_code = ? "
                "AND addresses LIKE ? ESCAPE '\\' AND area_sqm > 0 AND amount > 0 ORDER BY date DESC LIMIT 500",
                conn,
                params=[str(code), _like(text)],
            )
        df = self._whole_units(df).head(limit)
        out = []
        for r in df.itertuples(index=False):
            item = _row(r)
            item["address"] = str(r.addresses).strip() if isinstance(r.addresses, str) else None
            out.append(item)
        return out
