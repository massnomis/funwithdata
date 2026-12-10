"""Small SQLite log of low descents near Ben Gurion (LLBG), kept per Israel day so
the day's count survives restarts. Approximate: it counts planes seen descending
within 6 nm of the airport below 1,500 ft, not official landings."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Jerusalem")


def today_key() -> str:
    return datetime.now(TZ).date().isoformat()


class LandingLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._con.execute(
            """CREATE TABLE IF NOT EXISTS landings (
                   day TEXT NOT NULL, hex TEXT NOT NULL, reg TEXT, flight TEXT,
                   israeli INTEGER NOT NULL, seen_at INTEGER NOT NULL,
                   PRIMARY KEY (day, hex))"""
        )
        self._con.commit()

    def record(self, planes: list[dict]) -> None:
        day = today_key()
        rows = [
            (day, p["hex"], p["reg"], p["flight"], int(p["israeli"]), int(time.time()))
            for p in planes
            if p["low_descent"]
        ]
        if not rows:
            return
        with self._lock:
            self._con.executemany(
                "INSERT OR IGNORE INTO landings (day, hex, reg, flight, israeli, seen_at) VALUES (?,?,?,?,?,?)",
                rows,
            )
            self._con.commit()

    def counts_today(self) -> dict:
        with self._lock:
            row = self._con.execute(
                "SELECT COUNT(*), COALESCE(SUM(israeli), 0) FROM landings WHERE day = ?",
                (today_key(),),
            ).fetchone()
        return {"all": row[0], "israeli": row[1]}

    def recent(self, limit: int = 12) -> list[dict]:
        """Today's low descents, newest first: the same set that counts_today() counts."""
        with self._lock:
            rows = self._con.execute(
                "SELECT reg, flight, israeli, seen_at FROM landings WHERE day = ? ORDER BY seen_at DESC LIMIT ?",
                (today_key(), limit),
            ).fetchall()
        return [{"reg": r[0], "flight": r[1], "israeli": bool(r[2]), "seen_at": r[3]} for r in rows]
