"""Saved views and notes, with export and import. No Streamlit here.

The site is public and has no accounts, so by default a visitor's views and notes stay in their own
page session and are never written to disk. ``NADLAN_SHARED_WORKSPACE=1`` keeps one shared file
instead, which every visitor can read and change: only for a private deployment.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PATH = Path(os.environ.get("NADLAN_WORKSPACE", HERE / "data" / "pro_workspace.json"))
VERSION = 1
SHARED = os.environ.get("NADLAN_SHARED_WORKSPACE", "").strip() == "1"
# An imported workspace is untrusted input, like the watchlist upload:
# bound its size and shape before it reaches session state or a table.
IMPORT_MAX_BYTES = 1_000_000
MAX_VIEWS = 100
MAX_NOTES = 500
MAX_NAME_CHARS = 120
MAX_AUTHOR_CHARS = 80
MAX_NOTE_CHARS = 2_000


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def empty_workspace() -> dict:
    return {"version": VERSION, "views": [], "notes": [], "updated_at": None}


def _text(value: object, limit: int) -> str:
    return str(value or "").strip()[:limit]


def _clean(ws: object) -> dict:
    if not isinstance(ws, dict):
        return empty_workspace()
    out = empty_workspace()
    views = []
    for v in ws.get("views") or []:
        if not isinstance(v, dict) or not _text(v.get("name"), MAX_NAME_CHARS):
            continue
        payload = v.get("payload") if isinstance(v.get("payload"), dict) else {}
        clean_payload: dict = {}
        if payload.get("town"):
            clean_payload["town"] = _text(payload["town"], MAX_NAME_CHARS)
        try:
            threshold = float(payload["threshold"])
        except (KeyError, TypeError, ValueError):
            threshold = None
        if threshold is not None and threshold == threshold and abs(threshold) != float("inf"):
            clean_payload["threshold"] = min(50.0, max(0.5, threshold))
        views.append(
            {
                "name": _text(v["name"], MAX_NAME_CHARS),
                "payload": clean_payload,
                "created_at": _text(v.get("created_at"), 40),
            }
        )
        if len(views) >= MAX_VIEWS:
            break
    notes = []
    for n in ws.get("notes") or []:
        if not isinstance(n, dict) or not _text(n.get("text"), MAX_NOTE_CHARS):
            continue
        notes.append(
            {
                "town": _text(n.get("town"), MAX_NAME_CHARS),
                "text": _text(n["text"], MAX_NOTE_CHARS),
                "author": _text(n.get("author"), MAX_AUTHOR_CHARS),
                "created_at": _text(n.get("created_at"), 40),
            }
        )
        if len(notes) >= MAX_NOTES:
            break
    out["views"] = views
    out["notes"] = notes
    out["updated_at"] = _text(ws.get("updated_at"), 40) or None
    return out


def load_workspace(path: Path = DEFAULT_PATH) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty_workspace()
    return _clean(payload)


def save_workspace(ws: dict, path: Path = DEFAULT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _clean(ws)
    clean["updated_at"] = _now()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def add_view(ws: dict, name: str, payload: dict | None = None) -> dict:
    name = _text(name, MAX_NAME_CHARS)
    if not name:
        raise ValueError("A saved view needs a name")
    out = _clean(ws)
    out["views"] = [v for v in out["views"] if str(v.get("name")) != name]
    if len(out["views"]) >= MAX_VIEWS:
        raise ValueError(f"Saved views are capped at {MAX_VIEWS}; remove one first")
    out["views"].append({"name": name, "payload": dict(payload or {}), "created_at": _now()})
    return _clean(out)


def remove_view(ws: dict, name: str) -> dict:
    out = _clean(ws)
    out["views"] = [v for v in out["views"] if str(v.get("name")) != str(name)]
    return out


def add_note(ws: dict, town: str, text: str, author: str = "") -> dict:
    text = _text(text, MAX_NOTE_CHARS)
    if not text:
        raise ValueError("A note needs text")
    out = _clean(ws)
    if len(out["notes"]) >= MAX_NOTES:
        raise ValueError(f"Notes are capped at {MAX_NOTES}; remove one first")
    out["notes"].append(
        {
            "town": _text(town, MAX_NAME_CHARS),
            "text": text,
            "author": _text(author, MAX_AUTHOR_CHARS),
            "created_at": _now(),
        }
    )
    return out


def remove_note(ws: dict, index: int) -> dict:
    out = _clean(ws)
    if 0 <= int(index) < len(out["notes"]):
        out["notes"].pop(int(index))
    return out


def export_bytes(ws: dict) -> bytes:
    clean = _clean(ws)
    clean["version"] = VERSION
    return json.dumps(clean, ensure_ascii=False, indent=2).encode("utf-8")


def import_bytes(data: bytes | str) -> dict:
    if len(data) > IMPORT_MAX_BYTES:
        raise ValueError("That workspace file is too large to import")
    try:
        payload = json.loads(data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("Not a valid workspace JSON file") from exc
    if not isinstance(payload, dict) or not any(k in payload for k in ("views", "notes")):
        raise ValueError("Workspace JSON must contain 'views' or 'notes'")
    return _clean(payload)
