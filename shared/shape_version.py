"""Honest version for a file-served shape dataset.

File-served surfaces (Mapping Aliyah localities, Supermarket Explorer
areas) have no upstream dataset version: the build scripts assemble the
file from OpenStreetMap/CBS/Wikidata inputs and record no vintage. Rather
than invent one, the version is a content hash of the shape file itself,
labelled as such wherever it is shown. Two sites drawing the same file
name the same version; different files name different versions — which
is exactly the comparison a reader needs.

At build time the build script writes a sidecar
``<shape file>.version.json`` beside the shape file recording the hash.
At serve time ``file_version`` reads the sidecar and verifies it against
the file's actual bytes; a sidecar that no longer matches (file replaced
without rebuilding the sidecar) is ignored and the hash is recomputed
from the bytes, so a stale version is never shown. Without a sidecar
the hash is computed directly, cached on (path, mtime, size).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SIDECAR_SUFFIX = ".version.json"
VERSION_KIND = "content-hash"
_HASH_CHARS = 12

_cache: dict[tuple[str, float, int], str] = {}


def content_hash(path: str | Path) -> str:
    """Full sha256 hex of the file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def version_label(sha256_hex: str) -> str:
    """The version string shown to readers: a hash, labelled a hash."""
    return f"sha256:{sha256_hex[:_HASH_CHARS]} (גיבוב תוכן)"


def sidecar_path(path: str | Path) -> Path:
    return Path(str(path) + SIDECAR_SUFFIX)


def write_sidecar(path: str | Path, *, built_at: str | None = None) -> dict[str, Any]:
    """Record the shape file's content-hash version beside it.

    Called by build scripts right after writing the shape file. Returns
    the sidecar document.
    """
    p = Path(path)
    sha = content_hash(p)
    doc = {
        "version": version_label(sha),
        "version_kind": VERSION_KIND,
        "sha256": sha,
        "source_file": p.name,
        "built_at": built_at or datetime.now(timezone.utc).isoformat(),
    }
    sidecar_path(p).write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return doc


def _read_sidecar(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get("version_kind") != VERSION_KIND:
        return None
    if not isinstance(doc.get("sha256"), str) or not doc["sha256"]:
        return None
    return doc


def file_version(path: str | Path) -> dict[str, Any] | None:
    """{version, version_kind, sha256} for a shape file, or None.

    None only when the file itself cannot be read. A matching sidecar is
    used as-is; a mismatched or missing sidecar falls back to hashing
    the bytes (cached on mtime+size), so the version always describes
    the file actually served.
    """
    p = Path(path)
    try:
        stat = p.stat()
    except OSError:
        return None
    key = (str(p), stat.st_mtime, stat.st_size)
    sha = _cache.get(key)
    if sha is None:
        try:
            sha = content_hash(p)
        except OSError:
            return None
        _cache.clear()
        _cache[key] = sha
    sidecar = _read_sidecar(p)
    if sidecar is not None and sidecar["sha256"] == sha:
        version = sidecar.get("version")
        if not isinstance(version, str) or not version.strip():
            version = version_label(sha)
        return {"version": version, "version_kind": VERSION_KIND, "sha256": sha}
    return {"version": version_label(sha), "version_kind": VERSION_KIND, "sha256": sha}
