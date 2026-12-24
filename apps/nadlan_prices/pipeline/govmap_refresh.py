"""Daily step after over_deals.py: refresh the raw GovMap sales that the processed feed lacks.

    python -m pipeline.govmap_refresh

Fetches every sale dated after the newest processed one, up to today, and loads it into
govmap_deals. The load also retires raw rows the processed feed now covers, so a sale is not counted
twice when the feed catches up. "gap" rows (sales from before that date) are retired but not added.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from datetime import date, timedelta
from pathlib import Path

import db as nadlan_db

from pipeline import govmap_ingest, govmap_window


def refresh(conn: sqlite3.Connection, today: date, fetch=govmap_window.fetch) -> dict:
    newest = conn.execute("SELECT MAX(date) FROM deals").fetchone()[0]
    if not newest:
        raise RuntimeError("the deals table is empty, so there is no date to start from")
    start = date.fromisoformat(newest[:10]) + timedelta(days=1)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "window.jsonl"
        fetch(start, today, out)
        lines = out.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return govmap_ingest.ingest(conn, rows, start, today, "window")


def main() -> None:
    conn = sqlite3.connect(nadlan_db.default_path())
    conn.execute("PRAGMA busy_timeout=30000")  # the app may be reading
    try:
        print(f"govmap: {refresh(conn, date.today())}")
        print("newest sale on the site:", conn.execute("SELECT MAX(date) FROM sales").fetchone()[0])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
