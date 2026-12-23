"""SQLite store for the crawled pages, and the tables the app reads from it.

The crawler writes and the app reads at the same time, so the database runs in WAL mode.
No Streamlit here.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(
    os.environ.get("NADLAN_DB", Path(__file__).resolve().parent / "data" / "nadlan.sqlite")
)


def default_path() -> Path:
    """The database path, read from NADLAN_DB each time (DEFAULT_PATH is fixed at import)."""
    return Path(
        os.environ.get("NADLAN_DB", Path(__file__).resolve().parent / "data" / "nadlan.sqlite")
    )


PLACE_COLUMNS = [
    "kind",
    "id",
    "name",
    "settlement_id",
    "settlement_name",
    "lat",
    "lon",
    "price",
    "price_as_of",
    "change_pct",
    "yield",
    "price_increase",
    "country_price",
    "label",
    "vs_country",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS places (
    kind TEXT NOT NULL, id INTEGER NOT NULL, name TEXT, settlement_id INTEGER,
    settlement_name TEXT, lat REAL, lon REAL,
    PRIMARY KEY (kind, id)
);
CREATE TABLE IF NOT EXISTS series (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL, rooms TEXT NOT NULL,
    year INTEGER NOT NULL, month INTEGER NOT NULL, price REAL, country_price REAL,
    PRIMARY KEY (kind, id, market, rooms, year, month)
);
CREATE TABLE IF NOT EXISTS series_history (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL, rooms TEXT NOT NULL,
    year INTEGER NOT NULL, month INTEGER NOT NULL, price REAL, country_price REAL, deals INTEGER,
    PRIMARY KEY (kind, id, market, rooms, year, month)
);
CREATE TABLE IF NOT EXISTS summary (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL, rooms TEXT NOT NULL,
    last_year_avg REAL, change_pct REAL,
    PRIMARY KEY (kind, id, market, rooms)
);
CREATE TABLE IF NOT EXISTS indexes (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL,
    price_increase REAL, yield REAL, luxury REAL,
    PRIMARY KEY (kind, id, market)
);
CREATE TABLE IF NOT EXISTS neighborhoods (
    settlement_id INTEGER NOT NULL, id INTEGER NOT NULL, name TEXT,
    PRIMARY KEY (settlement_id, id)
);
CREATE TABLE IF NOT EXISTS neighborhood_rent (
    id INTEGER PRIMARY KEY, settlement_id INTEGER, name TEXT, price REAL
);
CREATE TABLE IF NOT EXISTS fetched (
    kind TEXT NOT NULL, id INTEGER NOT NULL, market TEXT NOT NULL,
    status TEXT NOT NULL, fetched_at TEXT NOT NULL, version TEXT,
    PRIMARY KEY (kind, id, market)
);
CREATE TABLE IF NOT EXISTS settlement_ids (id INTEGER PRIMARY KEY);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    # -- writing (the crawler) ---------------------------------------------------------

    def save_settlement_ids(self, ids: list[int]) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR IGNORE INTO settlement_ids VALUES (?)", [(i,) for i in ids]
            )

    def settlement_ids(self) -> list[int]:
        rows = self._db.execute("SELECT id FROM settlement_ids ORDER BY id").fetchall()
        return [r[0] for r in rows]

    def neighborhood_ids(self) -> list[int]:
        rows = self._db.execute("SELECT DISTINCT id FROM neighborhoods ORDER BY id").fetchall()
        return [r[0] for r in rows]

    def save_page(self, kind: str, market: str, page: dict) -> None:
        """Replace everything stored for one page with what the new file says."""
        pid = page["id"]
        with self._lock, self._db:
            db = self._db
            if market == "buy":  # the buy page owns the place's name and position
                db.execute(
                    "INSERT OR REPLACE INTO places VALUES (?,?,?,?,?,?,?)",
                    (
                        kind,
                        pid,
                        page["name"],
                        page["settlement_id"],
                        page["settlement_name"],
                        page["lat"],
                        page["lon"],
                    ),
                )
            elif kind == "settlement":  # keep the place row alive from the rent page alone
                db.execute(
                    "INSERT OR IGNORE INTO places VALUES (?,?,?,?,?,?,?)",
                    (
                        kind,
                        pid,
                        page["name"],
                        page["settlement_id"],
                        page["settlement_name"],
                        page["lat"],
                        page["lon"],
                    ),
                )
            db.execute("DELETE FROM series WHERE kind=? AND id=? AND market=?", (kind, pid, market))
            db.executemany(
                "INSERT OR REPLACE INTO series VALUES (?,?,?,?,?,?,?,?)",
                [(kind, pid, market, *row) for row in page["series"]],
            )
            db.execute(
                "DELETE FROM summary WHERE kind=? AND id=? AND market=?", (kind, pid, market)
            )
            db.executemany(
                "INSERT OR REPLACE INTO summary VALUES (?,?,?,?,?,?)",
                [(kind, pid, market, *row) for row in page["summary"]],
            )
            ix = page["indexes"]
            db.execute(
                "INSERT OR REPLACE INTO indexes VALUES (?,?,?,?,?,?)",
                (kind, pid, market, ix["price_increase"], ix["yield"], ix["luxury"]),
            )
            if kind == "settlement" and market == "buy":
                db.executemany(
                    "INSERT OR REPLACE INTO neighborhoods VALUES (?,?,?)",
                    [(pid, nid, title) for nid, title in page["neighborhoods"]],
                )
            if kind == "settlement" and market == "rent":
                db.executemany(
                    "INSERT OR REPLACE INTO neighborhood_rent VALUES (?,?,?,?)",
                    [
                        (nid, pid, title, price)
                        for nid, title, price in page["neighborhood_prices"]
                        if price is not None
                    ],
                )
            db.execute(
                "INSERT OR REPLACE INTO fetched VALUES (?,?,?,?,?,?)",
                (kind, pid, market, "ok", now_iso(), page["version"]),
            )

    def mark_missing(self, kind: str, place_id: int, market: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO fetched VALUES (?,?,?,?,?,?)",
                (kind, place_id, market, "missing", now_iso(), None),
            )

    def is_fresh(self, kind: str, place_id: int, market: str, max_age_days: float) -> bool:
        row = self._db.execute(
            "SELECT fetched_at FROM fetched WHERE kind=? AND id=? AND market=?",
            (kind, place_id, market),
        ).fetchone()
        if not row:
            return False
        fetched = datetime.fromisoformat(row[0])
        return datetime.now(UTC) - fetched < timedelta(days=max_age_days)

    # -- reading (the app) -------------------------------------------------------------

    def _frame(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self._db, params=params)

    def coverage(self) -> dict:
        def count(sql: str, *params) -> int:
            return self._db.execute(sql, params).fetchone()[0]

        version = self._db.execute(
            "SELECT version FROM fetched WHERE status='ok' AND version != '' "
            "ORDER BY fetched_at DESC LIMIT 1"
        ).fetchone()
        last = self._db.execute("SELECT MAX(fetched_at) FROM fetched").fetchone()[0]
        return {
            "settlements_known": count("SELECT COUNT(*) FROM settlement_ids"),
            "settlements": count(
                "SELECT COUNT(*) FROM fetched WHERE kind='settlement' AND market='buy' AND status='ok'"
            ),
            "settlements_rent": count(
                "SELECT COUNT(*) FROM fetched WHERE kind='settlement' AND market='rent' AND status='ok'"
            ),
            "neighborhoods_known": count("SELECT COUNT(DISTINCT id) FROM neighborhoods"),
            "neighborhoods": count(
                "SELECT COUNT(*) FROM fetched WHERE kind='neighborhood' AND market='buy' AND status='ok'"
            ),
            "data_version": version[0] if version else None,
            "last_fetched": last,
        }

    def places_table(self, kind: str, market: str, rooms: str) -> pd.DataFrame:
        """One row per place: price for ``rooms``, change, yield, and price against the nation.

        Neighbourhood rent exists only as one overall figure (``rooms == "all"``).
        """
        if kind == "neighborhood" and market == "rent":
            if rooms != "all":  # no per-size figures exist: an empty table with the usual columns
                return pd.DataFrame(
                    {
                        c: pd.Series(
                            dtype="object"
                            if c in ("kind", "name", "settlement_name", "price_as_of", "label")
                            else "float64"
                        )
                        for c in PLACE_COLUMNS
                    }
                )
            df = self._frame(
                """SELECT 'neighborhood' AS kind, p.id, p.name, p.settlement_id, p.settlement_name,
                          p.lat, p.lon, r.price AS price
                   FROM neighborhood_rent r JOIN places p ON p.kind='neighborhood' AND p.id = r.id"""
            )
            df["change_pct"] = float("nan")
            df["price_as_of"] = None
            df["yield"] = float("nan")
            df["price_increase"] = float("nan")
            df["country_price"] = float("nan")
        else:
            # The price is the last-year average. Where that is empty (no sales in the last year),
            # fall back to the newest monthly price in the series, and say which month it is from.
            df = self._frame(
                """SELECT p.kind, p.id, p.name, p.settlement_id, p.settlement_name, p.lat, p.lon,
                          COALESCE(s.last_year_avg, f.price) AS price,
                          CASE WHEN s.last_year_avg IS NULL THEN f.as_of END AS price_as_of,
                          CASE WHEN s.last_year_avg IS NULL THEN NULL ELSE s.change_pct END AS change_pct,
                          i.yield AS yield, i.price_increase AS price_increase
                   FROM places p
                   LEFT JOIN summary s ON s.kind=p.kind AND s.id=p.id AND s.market=? AND s.rooms=?
                   LEFT JOIN indexes i ON i.kind=p.kind AND i.id=p.id AND i.market='buy'
                   LEFT JOIN (
                       SELECT r.kind, r.id, r.price, printf('%04d-%02d', r.year, r.month) AS as_of
                       FROM series r
                       JOIN (SELECT kind, id, MAX(year*100+month) AS ym FROM series
                             WHERE market=? AND rooms=? AND price IS NOT NULL GROUP BY kind, id) m
                         ON m.kind=r.kind AND m.id=r.id AND m.ym=r.year*100+r.month
                       WHERE r.market=? AND r.rooms=?
                   ) f ON f.kind=p.kind AND f.id=p.id
                   WHERE p.kind=?""",
                (market, rooms, market, rooms, market, rooms, kind),
            )
            nation = self._frame(
                """SELECT kind, id, country_price FROM (
                       SELECT kind, id, country_price, ROW_NUMBER() OVER (
                           PARTITION BY kind, id ORDER BY year DESC, month DESC) AS rn
                       FROM series WHERE market=? AND rooms=? AND kind=? AND country_price IS NOT NULL
                   ) WHERE rn = 1""",
                (market, rooms, kind),
            )
            df = df.merge(nation, on=["kind", "id"], how="left")
        df["settlement_name"] = df["settlement_name"].fillna("")
        df["label"] = [
            n if kind == "settlement" or not s or n == s else f"{n}, {s}"
            for n, s in zip(df["name"], df["settlement_name"], strict=True)
        ]
        df["vs_country"] = df["price"] / df["country_price"]
        return df

    def series_table(self, kind: str, place_id: int, market: str, rooms: str) -> pd.DataFrame:
        """The published series where it has a quarter, our long-run archive series elsewhere."""
        df = self._frame(
            """SELECT year, month, price, country_price FROM series
               WHERE kind=? AND id=? AND market=? AND rooms=? ORDER BY year, month""",
            (kind, place_id, market, rooms),
        )
        try:
            older = self._frame(
                """SELECT h.year, h.month, h.price, h.country_price FROM series_history h
                   WHERE h.kind=? AND h.id=? AND h.market=? AND h.rooms=?
                     AND NOT EXISTS (
                         SELECT 1 FROM series s WHERE s.kind=h.kind AND s.id=h.id
                         AND s.market=h.market AND s.rooms=h.rooms
                         AND s.year=h.year AND s.month=h.month)""",
                (kind, place_id, market, rooms),
            )
        except (
            sqlite3.OperationalError,
            pd.errors.DatabaseError,
        ):  # before build_series_history.py has run
            older = None
        if older is not None and not older.empty:
            df = pd.concat([df, older], ignore_index=True)
        df = df.sort_values(["year", "month"]).reset_index(drop=True)
        df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
        return df

    def rooms_table(self, kind: str, place_id: int, market: str) -> pd.DataFrame:
        return self._frame(
            """SELECT rooms, last_year_avg, change_pct FROM summary
               WHERE kind=? AND id=? AND market=?""",
            (kind, place_id, market),
        )

    def place_index(self, kind: str, place_id: int, market: str = "buy") -> dict:
        row = self._db.execute(
            "SELECT price_increase, yield, luxury FROM indexes WHERE kind=? AND id=? AND market=?",
            (kind, place_id, market),
        ).fetchone()
        return dict(
            zip(("price_increase", "yield", "luxury"), row or (None, None, None), strict=True)
        )
