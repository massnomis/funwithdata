#!/usr/bin/env python3.11
"""Print Pro watchlist alerts for an external scheduler or notification hook.

    python3.11 ops/watchlist_check.py
    python3.11 ops/watchlist_check.py --json

Reads data/pro_watchlist.json and the same resolved-deals table as the app. Exit code 0 always;
an empty list means no alerts. Point a scheduler at this when alert delivery should happen
outside the browser.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import db  # noqa: E402
import pro  # noqa: E402
import sales_breakdown as sb  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()
    items = pro.watchlist_load()
    if not items:
        print("No towns on the watchlist.")
        return
    conn = sqlite3.connect(db.default_path())
    try:
        deals = sb.load_prepared(conn, date(2022, 1, 1))
    finally:
        conn.close()
    frame = pro.watchlist_evaluate(items, deals)
    alerts = frame[frame["alert"]] if not frame.empty else frame
    if args.json:
        payload = (
            alerts[
                [
                    "town",
                    "latest_date",
                    "deals_12m",
                    "median_ppm",
                    "change_pct",
                    "new_deals",
                    "alert_reason",
                ]
            ].to_dict("records")
            if not alerts.empty
            else []
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if alerts.empty:
        print("No watchlist alerts.")
        return
    for _, row in alerts.iterrows():
        print(f"{row['town']}: {row['alert_reason']} (latest deal {row['latest_date']})")


if __name__ == "__main__":
    main()
