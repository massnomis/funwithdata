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


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def empty_workspace() -> dict:
    return {"version": VERSION, "views": [], "notes": [], "updated_at": None}


def _clean(ws: object) -> dict:
    if not isinstance(ws, dict):
        return empty_workspace()
    out = empty_workspace()
    out["views"] = [v for v in (ws.get("views") or []) if isinstance(v, dict) and v.get("name")]
    out["notes"] = [n for n in (ws.get("notes") or []) if isinstance(n, dict) and n.get("text")]
    out["updated_at"] = ws.get("updated_at")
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
    name = str(name or "").strip()
    if not name:
        raise ValueError("A saved view needs a name")
    out = _clean(ws)
    out["views"] = [v for v in out["views"] if str(v.get("name")) != name]
    out["views"].append({"name": name, "payload": dict(payload or {}), "created_at": _now()})
    return out


def remove_view(ws: dict, name: str) -> dict:
    out = _clean(ws)
    out["views"] = [v for v in out["views"] if str(v.get("name")) != str(name)]
    return out


def add_note(ws: dict, town: str, text: str, author: str = "") -> dict:
    text = str(text or "").strip()
    if not text:
        raise ValueError("A note needs text")
    out = _clean(ws)
    out["notes"].append(
        {"town": str(town or ""), "text": text, "author": str(author or ""), "created_at": _now()}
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
    try:
        payload = json.loads(data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Not a valid workspace JSON file: {exc}") from exc
    if not isinstance(payload, dict) or not any(k in payload for k in ("views", "notes")):
        raise ValueError("Workspace JSON must contain 'views' or 'notes'")
    return _clean(payload)
