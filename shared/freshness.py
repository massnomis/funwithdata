"""Write static/freshness.json so the hub can report data age, not only HTTP 200.

Served at /app/static/freshness.json when server.enableStaticServing is on.
A failure to write must never break the page.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def publish(at: datetime | None, note: str, stale_after_s: int) -> None:
    try:
        folder = Path(__file__).resolve().parent / "static"
        folder.mkdir(exist_ok=True)
        payload = {
            "at": at.isoformat() if at is not None else None,
            "note": note,
            "stale_after_s": int(stale_after_s),
        }
        path = folder / "freshness.json"
        tmp = folder / "freshness.tmp"
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        return
