"""Municipal areas and city outlines for the supermarket maps.

Areas come from ziondata-core when ZIONDATA_TOWNS_SOURCE says so (shadow
compares, core serves; see shared/towns.py), otherwise from the same files
as before. Maps never break: the file is the last resort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from config import AREAS_FILE, CITY_SHAPES_FILE, TOWN_AREAS_FILE

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.append(str(_REPO))  # appended, so this folder's own modules win
try:
    from shared import provenance, shape_version, towns
except ImportError:  # no shared package: areas stay on the file, maps still work
    provenance = None
    shape_version = None
    towns = None


def _read(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _file_areas_doc() -> dict[str, Any]:
    """The areas document without core: the file."""
    return _read(AREAS_FILE)


def areas_doc_with_source() -> tuple[dict[str, Any], str]:
    """The municipal areas GeoJSON and where it came from.

    The source is ``file`` unless ZIONDATA_TOWNS_SOURCE=shadow|core, in
    which case shared/towns.py validates core against the town_areas
    references and falls back to the file document on any failure.
    Raises OSError/ValueError when no source has it.
    """
    if towns is None:
        return _read(AREAS_FILE), "file"
    return towns.areas_doc_with_source(
        _file_areas_doc,
        lambda: towns.required_ids_from_town_areas(TOWN_AREAS_FILE),
    )


def areas_provenance() -> dict[str, Any]:
    """Where the served areas document came from, for the map caption.

    {source, as_of, status, version, line_he}: the shared plain-Hebrew
    provenance line (shared/provenance.py), boundary version included
    when the adapter has one and stated unknown when it does not. If
    nothing has been served yet in this process (a footer on a page
    with no map), the document is served once so the line names the
    real source instead of guessing; a failure there yields an honest
    unknown line rather than breaking the page. Without the shared
    package the file is the only source there is.
    """
    if towns is None or provenance is None:
        return {
            "source": "file",
            "as_of": None,
            "status": None,
            "version": None,
            "line_he": (
                "מקור גבולות היישובים: הקובץ המקומי · תאריך העדכון אינו ידוע"
                " · גרסת הגבולות אינה ידועה"
            ),
        }
    prov = towns.areas_provenance()
    if prov.get("source") is None:
        try:
            areas_doc_with_source()
        except Exception:
            pass  # provenance stays unknown; the line below says so
        prov = towns.areas_provenance()
    if prov.get("version") is None and shape_version is not None:
        # File-served (or core without a version): name the areas file by
        # its content hash, labelled as such, instead of "unknown". The
        # sidecar written at build time is verified against the bytes.
        found = shape_version.file_version(AREAS_FILE)
        if found is not None:
            prov = {**prov, "version": found["version"]}
    return {
        **prov,
        "line_he": provenance.provenance_line_he(
            prov.get("source"),
            prov.get("as_of"),
            prov.get("status"),
            version=prov.get("version"),
        ),
    }


def areas_doc() -> dict[str, Any]:
    """The municipal areas GeoJSON. Raises OSError/ValueError when no source has it."""
    return areas_doc_with_source()[0]


def city_shapes() -> dict[str, Any]:
    """id -> {outline, polygons} for each city or council, from the file."""
    return _read(CITY_SHAPES_FILE)
