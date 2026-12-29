"""Town areas from ziondata-core, with the site's file as the safety net (B3).

The supermarket maps read one GeoJSON document: one feature per municipal
area, ``area_id`` = ``r<osm_id>``, properties ``name_he`` (short),
``full_he``, ``name_en``, ``regional``, ``lat``/``lon``, and the boundary
polygon. That document used to come only from ``areas.geojson`` (built by
``apps/supermarkets/tools/build_areas.py`` from OSM admin_level=8). Core now
serves the same layer as ``GET /v1/towns`` (names + centroid) joined with
``GET /v1/osm/geojson/cities`` (boundaries), so this adapter can build the
same document from core instead:

    ZIONDATA_TOWNS_SOURCE=file    (default) the file, exactly as before;
                                  core is never called.
    ZIONDATA_TOWNS_SOURCE=shadow  serve the file, fetch core at most once
                                  per TTL, and log how the two differ.
    ZIONDATA_TOWNS_SOURCE=core    serve core, validated; on any failure
                                  serve the last good core document, else
                                  the file. A visitor never sees an error
                                  because core is down.

Core is reached only through the vendored client
(``shared/ziondata_client.py``, copied unchanged from ziondata-core's
``client/ziondata_client.py``; re-copy it when core's client changes).
Env: ``ZIONDATA_CORE_URL`` (default http://127.0.0.1:8805),
``ZION_API_TOKEN`` (from a private env file, never committed),
``ZIONDATA_CLIENT_CACHE_DIR`` (the client's last-good disk cache),
``ZIONDATA_TOWNS_TTL_S`` (how long a validated core document is reused,
default 3600), ``ZIONDATA_TOWNS_TIMEOUT_S`` (default 10).

Validation, before a core document may replace the file: both answers
non-empty and not truncated, meta not failed/partial, no duplicate ids,
every served feature has a name, a finite centroid and a real
Polygon/MultiPolygon, and the result covers every ``town_areas.json``
reference. Core currently misses one referenced area (r3118471, Shomron
Regional Council, absent from the core import on 2026-12-27 while core
holds 23 areas the supermarkets do not reference). Dropping it would lose
that council's outline and its stores' town, so a small number of missing
or invalid referenced areas are filled from the file document, loudly
logged, and the source is reported as ``core+file-fill``. If core covers
less than 95% of the referenced areas the import itself is broken, not
one relation, and the whole core document is rejected for the file.
Extra core areas are always filtered out: only referenced ids are served.

Mapping Aliyah is different: its 1,708 localities carry founding years,
population and outlines core does not have, and no osm_id join key, so
core must never replace that file. ``mapping_shadow`` only compares names
and logs the overlap, in shadow and core mode alike, until Samuel decides
the geometry question.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import statistics
import threading
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

try:  # imported as shared.towns (the normal route)
    from shared.ziondata_client import ZiondataClient
except ImportError:  # shared/ itself on sys.path
    from ziondata_client import ZiondataClient  # type: ignore[no-redef]

log = logging.getLogger(__name__)

MODES = ("file", "shadow", "core")
REGIONAL_PREFIX = "מועצה אזורית"
# The prefixes build_areas.py strips for the short name, in its order.
SHORT_PREFIXES = ("מועצה אזורית ", "מועצה מקומית ", "עיריית ", "עירית ")
MIN_CORE_COVERAGE = 0.95
DEFAULT_TTL_S = 3600.0
RETRY_S = 60.0  # after a core failure, do not wait on it again this long
TOWNS_LIMIT = 1000  # core's cap; the layer is 278 towns at B3 time


class TownsValidationError(ValueError):
    """A core answer that must not replace the file document."""


def source_mode(environ: dict | None = None) -> str:
    """The configured source; anything unknown reads as ``file`` (fail safe)."""
    raw = (environ if environ is not None else os.environ).get("ZIONDATA_TOWNS_SOURCE", "file")
    mode = str(raw).strip().lower()
    return mode if mode in MODES else "file"


def _env_float(environ: dict, name: str, default: float) -> float:
    try:
        value = float(environ.get(name, ""))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


_required_cache: dict[str, tuple[float, int, frozenset]] = {}
_required_lock = threading.Lock()


def required_ids_from_town_areas(path: str | Path) -> set[str]:
    """The area ids ``town_areas.json`` references; empty when unreadable.

    An empty set makes the adapter serve the file: without the reference
    list there is no way to prove a core document covers the towns the
    stores point at, so core is not attempted.
    """
    try:
        stat = Path(path).stat()
    except OSError:
        stat = None
    if stat is not None:
        with _required_lock:
            hit = _required_cache.get(str(path))
        if hit and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
            return set(hit[2])
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as err:
        log.warning("town_areas unreadable (%s); towns stay on the file", err)
        return set()
    if not isinstance(doc, dict):
        log.warning("town_areas is not an object; towns stay on the file")
        return set()
    ids = {v for v in doc.values() if isinstance(v, str) and v}
    if stat is not None:
        with _required_lock:
            _required_cache[str(path)] = (stat.st_mtime, stat.st_size, frozenset(ids))
    return ids


def short_name(full_he: str) -> str:
    for prefix in SHORT_PREFIXES:
        if full_he.startswith(prefix):
            return full_he[len(prefix) :]
    return full_he


def _clean_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().strip("\u200e\u200f").strip()


def _payload(result: Any) -> dict:
    payload = getattr(result, "payload", result)
    if not isinstance(payload, dict):
        raise TownsValidationError("core answer is not an object")
    return payload


def _check_meta(result: Any, payload: dict, what: str) -> None:
    meta = getattr(result, "meta", None) or payload.get("meta") or {}
    status = meta.get("status") if isinstance(meta, dict) else None
    if status in ("failed", "partial"):
        raise TownsValidationError(f"core {what} meta status is {status}")


_STATUS_RANK = {"fresh": 0, "late": 1, "stale": 2, "partial": 3, "failed": 4}


def _meta_provenance(
    *results: Any,
) -> tuple[str | None, str | None, str | None]:
    """(as_of, status, version) for a served core document, from its metas.

    The document is only as new and as fresh as its oldest, least fresh
    input, so as_of is the earliest source/fetch/publish time across the
    answers and status the worst of them. Anything malformed is unknown,
    never guessed (shared/provenance.py words it for the visitor).
    """
    as_of: str | None = None
    status: str | None = None
    versions: list[str] = []
    for result in results:
        payload = getattr(result, "payload", result)
        meta = getattr(result, "meta", None)
        if not isinstance(meta, dict) and isinstance(payload, dict):
            meta = payload.get("meta")
        if not isinstance(meta, dict):
            continue
        for field in ("source_time", "fetched_at", "published_at"):
            value = meta.get(field)
            if isinstance(value, str) and value:
                if as_of is None or value < as_of:
                    as_of = value
                break
        word = meta.get("status")
        if word in _STATUS_RANK and (
            status is None or _STATUS_RANK[word] > _STATUS_RANK[status]
        ):
            status = word
        # Boundary/dataset version, only when an envelope actually carries
        # one (today's core envelopes do not, so this stays unknown).
        for field in ("version", "dataset_version", "revision"):
            value = meta.get(field)
            if isinstance(value, (str, int)) and str(value).strip():
                if str(value).strip() not in versions:
                    versions.append(str(value).strip())
                break
    # Differing input versions are named as differing, never merged away.
    version = " + ".join(versions) if versions else None
    return as_of, status, version


def _towns_by_id(result: Any) -> dict[str, dict]:
    payload = _payload(result)
    _check_meta(result, payload, "towns")
    towns = payload.get("towns")
    if not isinstance(towns, list) or not towns:
        raise TownsValidationError("core towns answer is empty")
    if payload.get("truncated"):
        raise TownsValidationError("core towns answer is truncated")
    total, count = payload.get("total"), payload.get("count")
    if isinstance(total, int) and isinstance(count, int) and count < total:
        raise TownsValidationError(f"core towns answer has {count} of {total} towns")
    by_id: dict[str, dict] = {}
    for town in towns:
        if not isinstance(town, dict):
            raise TownsValidationError("core town is not an object")
        osm_id = town.get("osm_id")
        if isinstance(osm_id, bool) or not isinstance(osm_id, int) or osm_id <= 0:
            raise TownsValidationError(f"core town has a bad osm_id: {osm_id!r}")
        area_id = f"r{osm_id}"
        if area_id in by_id:
            raise TownsValidationError(f"core towns answer repeats {area_id}")
        by_id[area_id] = town
    return by_id


def _geo_by_id(result: Any) -> dict[str, dict]:
    payload = _payload(result)
    _check_meta(result, payload, "cities geojson")
    features = payload.get("features")
    if not isinstance(features, list) or not features:
        raise TownsValidationError("core cities geojson is empty")
    if payload.get("truncated"):
        raise TownsValidationError("core cities geojson is truncated")
    by_id: dict[str, dict] = {}
    for feature in features:
        if not isinstance(feature, dict):
            raise TownsValidationError("core geojson feature is not an object")
        osm_id = feature.get("id")
        if isinstance(osm_id, bool) or not isinstance(osm_id, int) or osm_id <= 0:
            raise TownsValidationError(f"core geojson feature has a bad id: {osm_id!r}")
        area_id = f"r{osm_id}"
        if area_id in by_id:
            raise TownsValidationError(f"core cities geojson repeats {area_id}")
        by_id[area_id] = feature
    return by_id


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _valid_geometry(geometry: Any) -> bool:
    if not isinstance(geometry, dict):
        return False
    coords = geometry.get("coordinates")
    if geometry.get("type") == "Polygon":
        polygons = [coords]
    elif geometry.get("type") == "MultiPolygon":
        polygons = coords
    else:
        return False
    if not isinstance(polygons, list) or not polygons:
        return False
    for polygon in polygons:
        if not isinstance(polygon, list) or not polygon:
            return False
        for ring in polygon:
            if not isinstance(ring, list) or len(ring) < 4:
                return False
            for point in ring:
                if (
                    not isinstance(point, (list, tuple))
                    or len(point) < 2
                    or not _finite_number(point[0])
                    or not _finite_number(point[1])
                    or not -180 <= point[0] <= 180
                    or not -90 <= point[1] <= 90
                ):
                    return False
    return True


def _core_feature(area_id: str, town: dict, geo_feature: dict) -> dict | None:
    """One file-shaped feature from core, or None when it is not usable."""
    full_he = _clean_name(town.get("name_he")) or _clean_name(town.get("name"))
    name_he = short_name(full_he)
    centroid = town.get("centroid") if isinstance(town.get("centroid"), dict) else {}
    lat, lon = centroid.get("lat"), centroid.get("lon")
    bbox = town.get("bbox")
    if not (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and all(_finite_number(v) for v in bbox)
        and bbox[0] <= bbox[2]
        and bbox[1] <= bbox[3]
    ):
        bbox = None
    geometry = geo_feature.get("geometry")
    if (
        not full_he
        or not name_he
        or not _finite_number(lat)
        or not _finite_number(lon)
        or not -90 <= lat <= 90
        or not -180 <= lon <= 180
        or not _valid_geometry(geometry)
    ):
        return None
    return {
        "type": "Feature",
        "properties": {
            "area_id": area_id,
            "name_he": name_he,
            "full_he": full_he,
            "name_en": _clean_name(town.get("name_en")),
            "regional": full_he.startswith(REGIONAL_PREFIX),
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            # Core's bbox, so place lists need not walk every vertex of
            # the unsimplified boundary to find a town's bounds. The file
            # document has no bbox; readers fall back to the geometry.
            **({"bbox": [round(float(v), 5) for v in bbox]} if bbox else {}),
        },
        "geometry": geometry,
    }


def _file_features(doc: dict | None) -> dict[str, dict]:
    features = (doc or {}).get("features") or []
    out: dict[str, dict] = {}
    for feature in features:
        if isinstance(feature, dict):
            props = feature.get("properties")
            area_id = props.get("area_id") if isinstance(props, dict) else None
            if isinstance(area_id, str) and area_id:
                out.setdefault(area_id, feature)
    return out


def transform_areas(
    towns_result: Any,
    geo_result: Any,
    required_ids: Collection[str],
    fallback_doc: dict | None = None,
    *,
    min_coverage: float = MIN_CORE_COVERAGE,
) -> tuple[dict, dict]:
    """Build the areas document from core answers, filtered to referenced ids.

    Returns ``(doc, report)``. Raises TownsValidationError when the core
    answers as a whole must not be served. Referenced ids core misses (or
    serves unusably) are filled from ``fallback_doc`` when it has them and
    core still covers at least ``min_coverage`` of the references; the
    report names them in ``filled_from_file``. Feature order follows the
    file document, so map drawing and place lists keep their order.
    """
    required = {str(a) for a in required_ids if a}
    if not required:
        raise TownsValidationError("no referenced area ids to validate against")
    towns = _towns_by_id(towns_result)
    geo = _geo_by_id(geo_result)
    file_by_id = _file_features(fallback_doc)

    core_features: dict[str, dict] = {}
    invalid: list[str] = []
    for area_id in sorted(required):
        town, geo_feature = towns.get(area_id), geo.get(area_id)
        if town is None or geo_feature is None:
            continue
        feature = _core_feature(area_id, town, geo_feature)
        if feature is None:
            invalid.append(area_id)
        else:
            core_features[area_id] = feature

    missing = sorted(required - set(core_features))
    coverage = len(core_features) / len(required)
    unfilled = [a for a in missing if a not in file_by_id]
    if unfilled:
        raise TownsValidationError(
            f"core misses referenced areas the file cannot fill: {', '.join(unfilled)}"
        )
    if missing and coverage < min_coverage:
        raise TownsValidationError(
            f"core covers {len(core_features)} of {len(required)} referenced areas "
            f"({coverage:.1%}), below the {min_coverage:.0%} floor"
        )

    order = [a for a in file_by_id if a in required]
    order += sorted(required - set(order))
    features = [
        core_features[a] if a in core_features else copy.deepcopy(file_by_id[a]) for a in order
    ]
    report = {
        "core_towns": len(towns),
        "core_features": len(geo),
        "required": len(required),
        "served": len(features),
        "from_core": len(core_features),
        "filled_from_file": missing,
        "invalid_in_core": invalid,
        "extra_in_core": sorted((set(towns) | set(geo)) - required),
        "towns_from_cache": bool(getattr(towns_result, "from_cache", False)),
        "geo_from_cache": bool(getattr(geo_result, "from_cache", False)),
    }
    return {"type": "FeatureCollection", "features": features}, report


def _vertex_count(geometry: Any) -> int:
    if not isinstance(geometry, dict):
        return 0
    coords = geometry.get("coordinates") or []
    polygons = [coords] if geometry.get("type") == "Polygon" else coords
    try:
        return sum(len(ring) for polygon in polygons for ring in polygon)
    except TypeError:
        return 0


def compare_areas(
    file_doc: dict,
    required_ids: Collection[str],
    towns_result: Any,
    geo_result: Any,
) -> dict:
    """How core differs from the file document, without serving either.

    Raises TownsValidationError on a globally unusable core answer (empty,
    truncated, failed meta, duplicate ids); per-area differences are
    reported, not raised.
    """
    required = {str(a) for a in required_ids if a}
    towns = _towns_by_id(towns_result)
    geo = _geo_by_id(geo_result)
    file_by_id = _file_features(file_doc)

    name_diffs: dict[str, list[dict]] = {
        "name_he": [],
        "full_he": [],
        "name_en": [],
        "regional": [],
    }
    centroid_km: list[tuple[float, str]] = []
    core_vertices = 0
    for area_id in sorted(required & set(file_by_id)):
        town, geo_feature = towns.get(area_id), geo.get(area_id)
        if town is None or geo_feature is None:
            continue
        feature = _core_feature(area_id, town, geo_feature)
        if feature is None:
            continue
        core_vertices += _vertex_count(feature["geometry"])
        raw_props = file_by_id[area_id].get("properties")
        file_props = raw_props if isinstance(raw_props, dict) else {}
        for key in name_diffs:
            if file_props.get(key) != feature["properties"].get(key):
                name_diffs[key].append(
                    {
                        "area_id": area_id,
                        "file": file_props.get(key),
                        "core": feature["properties"].get(key),
                    }
                )
        if _finite_number(file_props.get("lat")) and _finite_number(file_props.get("lon")):
            # Rough km: enough to rank label/dot movement, not a survey.
            dy = (feature["properties"]["lat"] - file_props["lat"]) * 111.0
            dx = (feature["properties"]["lon"] - file_props["lon"]) * 96.0
            centroid_km.append((math.hypot(dx, dy), area_id))
    centroid_km.sort()
    distances = [d for d, _ in centroid_km]
    return {
        "file_features": len(file_by_id),
        "required": len(required),
        "core_towns": len(towns),
        "core_features": len(geo),
        "missing_from_core": sorted(required - (set(towns) & set(geo))),
        "extra_in_core": sorted((set(towns) | set(geo)) - required),
        "name_diffs": name_diffs,
        "centroid_km": {
            "median": round(statistics.median(distances), 3) if distances else None,
            "p90": round(distances[int(len(distances) * 0.9)], 3) if distances else None,
            "max": round(distances[-1], 3) if distances else None,
            "worst": [{"area_id": a, "km": round(d, 3)} for d, a in centroid_km[-5:][::-1]],
        },
        "vertices": {
            "file": sum(_vertex_count(f.get("geometry")) for f in file_by_id.values()),
            "core_filtered": core_vertices,
        },
    }


_SEPARATORS = re.compile(r"[-\u2010-\u2015\u05be_]+")


def _norm_name(value: Any) -> str:
    return " ".join(_SEPARATORS.sub(" ", _clean_name(value)).casefold().split())


def mapping_diff(collection: dict, towns: list[dict]) -> dict:
    """Name overlap between Mapping Aliyah localities and core towns.

    Counts only: there is no osm_id on a locality, names repeat (three
    Rafats), and core has none of the founding/population data, so this
    can never become a merge key on its own. It answers one question: how
    much of core's town list the locality file already names.
    """
    by_he: dict[str, list[str]] = {}
    by_en: dict[str, list[str]] = {}
    for feature in collection.get("features") or []:
        if not isinstance(feature, dict):
            continue
        raw_props = feature.get("properties")
        props = raw_props if isinstance(raw_props, dict) else {}
        key = props.get("key") or ""
        if _norm_name(props.get("name_he")):
            by_he.setdefault(_norm_name(props["name_he"]), []).append(key)
        if _norm_name(props.get("name")):
            by_en.setdefault(_norm_name(props["name"]), []).append(key)

    matched, ambiguous, unmatched = [], [], []
    for town in towns:
        if not isinstance(town, dict):
            continue
        full_he = _clean_name(town.get("name_he")) or _clean_name(town.get("name"))
        hits = (
            by_he.get(_norm_name(full_he))
            or by_he.get(_norm_name(short_name(full_he)))
            or by_en.get(_norm_name(town.get("name_en")))
            or []
        )
        entry = {
            "osm_id": town.get("osm_id"),
            "name_he": full_he,
            "name_en": _clean_name(town.get("name_en")),
            "locality_keys": hits,
        }
        if len(hits) == 1:
            matched.append(entry)
        elif len(hits) > 1:
            ambiguous.append(entry)
        else:
            unmatched.append(entry)
    return {
        "localities": len(collection.get("features") or []),
        "core_towns": len(towns),
        "matched": len(matched),
        "ambiguous": ambiguous,
        "unmatched": unmatched,
    }


class TownsAdapter:
    """One process's towns source: mode, cache, throttling, fallback."""

    def __init__(
        self,
        client: Any = None,
        *,
        environ: dict | None = None,
        clock: Callable[[], float] = time.monotonic,
        retry_s: float = RETRY_S,
    ):
        self._client = client
        self._environ = environ
        self._clock = clock
        self._retry_s = retry_s
        self._lock = threading.Lock()
        # (required, expires_at, doc, source, as_of, status, version) for
        # the last good validated core document; kept past expiry as the
        # fallback, with the meta it arrived with.
        self._cache: tuple | None = None
        # Where the last served document came from, for the visitor-facing
        # provenance line (shared/provenance.py). Unknown until first serve.
        self._provenance: dict = {
            "source": None,
            "as_of": None,
            "status": None,
            "version": None,
        }
        self._next_try = 0.0
        self._shadow_next = 0.0
        self._mapping_next = 0.0
        self._warned_unknown_mode = False

    @property
    def environ(self) -> dict:
        return self._environ if self._environ is not None else os.environ

    def mode(self) -> str:
        raw = str(self.environ.get("ZIONDATA_TOWNS_SOURCE", "file")).strip().lower()
        if raw not in MODES:
            if not self._warned_unknown_mode:
                self._warned_unknown_mode = True
                log.warning(
                    "ZIONDATA_TOWNS_SOURCE=%r is not file|shadow|core; serving the file",
                    raw,
                )
            return "file"
        return raw

    def _ttl_s(self) -> float:
        return min(_env_float(self.environ, "ZIONDATA_TOWNS_TTL_S", DEFAULT_TTL_S), 86400.0)

    def _get_client(self) -> Any:
        if self._client is None:
            timeout = _env_float(self.environ, "ZIONDATA_TOWNS_TIMEOUT_S", 10.0)
            # Env (URL, token, cache dir) is read by the client itself.
            self._client = ZiondataClient(timeout_s=timeout)
        return self._client

    def _fetch_core(
        self, required: set[str], fallback_doc: dict | None
    ) -> tuple[dict, str, str | None, str | None, str | None]:
        client = self._get_client()
        towns_result = client.towns(limit=TOWNS_LIMIT)
        geo_result = client.geojson("cities")
        doc, report = transform_areas(towns_result, geo_result, required, fallback_doc)
        source = "core+file-fill" if report["filled_from_file"] else "core"
        log.info(
            "towns served from %s: %d areas (%d core, filled from file: %s, "
            "%d extra core areas filtered out, client cache towns=%s geo=%s)",
            source,
            report["served"],
            report["from_core"],
            ", ".join(report["filled_from_file"]) or "none",
            len(report["extra_in_core"]),
            report["towns_from_cache"],
            report["geo_from_cache"],
        )
        as_of, status, version = _meta_provenance(towns_result, geo_result)
        return doc, source, as_of, status, version

    def _record(
        self,
        source: str,
        as_of: str | None = None,
        status: str | None = None,
        version: str | None = None,
    ) -> None:
        self._provenance = {
            "source": source,
            "as_of": as_of,
            "status": status,
            "version": version,
        }

    def provenance(self) -> dict:
        """{source, as_of, status, version} of the last document served."""
        return dict(self._provenance)

    def areas(
        self,
        fallback: Callable[[], dict],
        required_ids: Collection[str] | Callable[[], Collection[str]] | None = None,
    ) -> tuple[dict, str]:
        """The areas document and where it came from.

        ``fallback`` loads the site's current document (the file, or the
        shared geo layer over it). ``required_ids`` are the town_areas
        references a core document must cover; without them core is never
        attempted. Sources: ``file``, ``shadow-file``, ``core``,
        ``core+file-fill``, ``last-good``.
        """
        mode = self.mode()
        if mode == "file":
            doc = fallback()
            self._record("file")
            return doc, "file"
        required = set(required_ids() if callable(required_ids) else required_ids or ())
        if not required:
            log.warning("towns: no referenced area ids; serving the file in %s mode", mode)
            doc = fallback()
            self._record("file")
            return doc, "file"
        if mode == "shadow":
            doc = fallback()
            self._record("shadow-file")
            self._shadow_compare(doc, required)
            return doc, "shadow-file"
        return self._core_areas(fallback, required)

    def _core_areas(self, fallback: Callable[[], dict], required: set[str]) -> tuple[dict, str]:
        key = frozenset(required)
        with self._lock:
            now = self._clock()
            if self._cache and self._cache[0] == key and now < self._cache[1]:
                self._record(self._cache[3], self._cache[4], self._cache[5], self._cache[6])
                return copy.deepcopy(self._cache[2]), self._cache[3]
            if now >= self._next_try:
                fallback_doc, fallback_error = None, None
                try:
                    fallback_doc = fallback()
                except Exception as err:  # core may still cover everything
                    fallback_error = err
                try:
                    doc, source, as_of, status, version = self._fetch_core(required, fallback_doc)
                except Exception as err:
                    self._next_try = self._clock() + self._retry_s
                    log.warning(
                        "towns: core unusable (%s: %s); falling back",
                        type(err).__name__,
                        err,
                    )
                else:
                    self._cache = (
                        key, self._clock() + self._ttl_s(), doc, source,
                        as_of, status, version,
                    )
                    self._record(source, as_of, status, version)
                    return copy.deepcopy(doc), source
                if self._cache and self._cache[0] == key:
                    log.warning("towns: serving the last good core document")
                    # A last-good copy is never fresh, whatever it said then.
                    self._record("last-good", self._cache[4], "stale", self._cache[6])
                    return copy.deepcopy(self._cache[2]), "last-good"
                if fallback_doc is not None:
                    self._record("file")
                    return fallback_doc, "file"
                raise fallback_error  # type: ignore[misc]
            # Throttled after a failure: last good, else the file, no wait.
            if self._cache and self._cache[0] == key:
                self._record("last-good", self._cache[4], "stale", self._cache[6])
                return copy.deepcopy(self._cache[2]), "last-good"
            doc = fallback()
            self._record("file")
            return doc, "file"

    def _shadow_compare(self, file_doc: dict, required: set[str]) -> dict | None:
        # Claim the slot, then fetch outside the lock: shadow observes the
        # map, it must not make other requests wait on core.
        with self._lock:
            now = self._clock()
            if now < self._shadow_next:
                return None
            self._shadow_next = now + self._ttl_s()
        try:
            client = self._get_client()
            summary = compare_areas(
                file_doc,
                required,
                client.towns(limit=TOWNS_LIMIT),
                client.geojson("cities"),
            )
        except Exception as err:
            with self._lock:
                self._shadow_next = self._clock() + self._retry_s
            log.warning(
                "towns shadow: core compare failed (%s: %s); file served",
                type(err).__name__,
                err,
            )
            return None
        diffs = sum(len(v) for v in summary["name_diffs"].values())
        log.info(
            "towns shadow: file %d areas, core %d towns; missing from core: %s; "
            "%d extra core areas; %d name diffs; centroid move median %s km, "
            "max %s km; vertices file %d, core %d",
            summary["file_features"],
            summary["core_towns"],
            ", ".join(summary["missing_from_core"]) or "none",
            len(summary["extra_in_core"]),
            diffs,
            summary["centroid_km"]["median"],
            summary["centroid_km"]["max"],
            summary["vertices"]["file"],
            summary["vertices"]["core_filtered"],
        )
        return summary

    def mapping_shadow(self, collection: dict) -> dict | None:
        """Compare Mapping Aliyah localities with core towns; serve nothing.

        Runs in shadow and core mode alike (core mode never replaces the
        locality file), throttled like the areas shadow, and never raises:
        a compare failure must not break the map it only observes.
        """
        if self.mode() == "file":
            return None
        with self._lock:
            now = self._clock()
            if now < self._mapping_next:
                return None
            self._mapping_next = now + self._ttl_s()
        try:
            result = self._get_client().towns(limit=TOWNS_LIMIT)
            payload = _payload(result)
            _check_meta(result, payload, "towns")
            towns = payload.get("towns") or []
            if not towns or payload.get("truncated"):
                raise TownsValidationError("core towns answer empty or truncated")
            summary = mapping_diff(collection, towns)
        except Exception as err:
            with self._lock:
                self._mapping_next = self._clock() + self._retry_s
            log.warning(
                "mapping towns shadow: compare failed (%s: %s); file served",
                type(err).__name__,
                err,
            )
            return None
        log.info(
            "mapping towns shadow: %d localities, %d core towns, %d matched by "
            "name, %d ambiguous, %d unmatched; file served (geometry decision "
            "pending)",
            summary["localities"],
            summary["core_towns"],
            summary["matched"],
            len(summary["ambiguous"]),
            len(summary["unmatched"]),
        )
        return summary


_default = TownsAdapter()


def areas_doc_with_source(
    fallback: Callable[[], dict],
    required_ids: Collection[str] | Callable[[], Collection[str]] | None = None,
    *,
    adapter: TownsAdapter | None = None,
) -> tuple[dict, str]:
    return (adapter or _default).areas(fallback, required_ids)


def areas_doc(
    fallback: Callable[[], dict],
    required_ids: Collection[str] | Callable[[], Collection[str]] | None = None,
    *,
    adapter: TownsAdapter | None = None,
) -> dict:
    return areas_doc_with_source(fallback, required_ids, adapter=adapter)[0]


def mapping_shadow(collection: dict, *, adapter: TownsAdapter | None = None) -> dict | None:
    return (adapter or _default).mapping_shadow(collection)


def areas_provenance(*, adapter: TownsAdapter | None = None) -> dict:
    """{source, as_of, status, version} of the last areas document served.

    Call after areas_doc_with_source(); before any serve the fields are
    None and the provenance line says unknown rather than guessing.
    """
    return (adapter or _default).provenance()
