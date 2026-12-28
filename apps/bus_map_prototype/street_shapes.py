"""Street-true route geometry from the GTFS shapes store the buses app builds.

`apps/buses/gtfs_feed.py` boils the Ministry of Transport GTFS feed
(shapes.txt + trips.txt) down to a compact store of `.npy` arrays:

    route_ids.npy     GTFS route_id (= Stride line_ref) of every route, sorted
    route_shape.npy   index of each route's representative shape
    shape_offsets.npy where each shape's points start in the arrays below
    coords.npy        [lon, lat] of every point (float32, simplified to ~4 m)
    dist.npy          metres along the shape at each point (float32)
    meta.json         feed version, build time, counts

This module reads that store with the standard library only (no numpy:
the bus map's requirements stay as they are). The `.npy` files are
memory-mapped and viewed through `memoryview.cast`, so the national
coords array never sits in RAM; only the one route being drawn is
copied out. Keyed by line_ref, because that is the GTFS route_id —
Stride's internal gtfs_route_id is a different number and is NOT a key
into this store.

Where the store lives, first complete directory wins:

1. $GTFS_SHAPES_DIR (explicit override; point it at the buses app's
   data/gtfs on the PC if the layouts below do not match)
2. <this dir>/data/gtfs                     (a copy beside the server)
3. <this dir>/../buses/data/gtfs            (this repo: apps/buses)
4. <this dir>/../funwithdata/apps/buses/data/gtfs
   (the PC: ~/bus-map-prototype beside ~/funwithdata)
5. ~/funwithdata/apps/buses/data/gtfs

The buses app writes DISK_CACHE_DIR="data" relative to its own working
directory, so on the PC the expected store is
~/funwithdata/apps/buses/data/gtfs (when the buses app runs from
apps/buses). Nothing here downloads or builds the feed: if the store is
absent, callers get None and must label geometry "missing" rather than
drawing straight stop-to-stop lines.
"""

from __future__ import annotations

import ast
import bisect
import json
import math
import mmap
import os
import struct
import threading
import time
from pathlib import Path

_FILES = ("route_ids.npy", "route_shape.npy", "shape_offsets.npy",
          "coords.npy", "dist.npy", "meta.json")
# .npy descr -> memoryview cast format. The store writes <i8/<i4/<f4;
# the rest are accepted so a rebuilt store with wider types still loads.
_CAST = {"i8": "q", "i4": "i", "i2": "h", "u8": "Q", "u4": "I",
         "f8": "d", "f4": "f"}


def _read_npy(path: Path):
    """(memoryview of the flat data, shape, mmap) for one .npy file.

    Raises ValueError/OSError on anything that is not a plain numeric
    .npy array this reader understands; the caller treats that as
    "store unavailable", never as geometry."""
    f = open(path, "rb")
    try:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    finally:
        f.close()
    try:
        if mm[:6] != b"\x93NUMPY":
            raise ValueError(f"{path.name}: not a .npy file")
        major = mm[6]
        if major == 1:
            (header_len,) = struct.unpack_from("<H", mm, 8)
            header_at = 10
        elif major in (2, 3):
            (header_len,) = struct.unpack_from("<I", mm, 8)
            header_at = 12
        else:
            raise ValueError(f"{path.name}: unsupported .npy version {major}")
        header = ast.literal_eval(
            mm[header_at:header_at + header_len].decode("latin1").strip())
        if header.get("fortran_order"):
            raise ValueError(f"{path.name}: fortran order not supported")
        descr = str(header.get("descr", ""))
        endian, kind = descr[:1], descr[1:]
        if kind not in _CAST or endian not in "<|=":
            raise ValueError(f"{path.name}: unsupported dtype {descr!r}")
        if endian == ">" or (endian == "=" and struct.pack("=H", 1) != struct.pack("<H", 1)):
            raise ValueError(f"{path.name}: big-endian store not supported")
        shape = tuple(int(n) for n in header.get("shape", ()))
        count = 1
        for n in shape:
            count *= n
        data_at = header_at + header_len
        view = memoryview(mm)[data_at:data_at + count * struct.calcsize(_CAST[kind])]
        if len(view) < count * struct.calcsize(_CAST[kind]):
            raise ValueError(f"{path.name}: truncated")
        return view.cast(_CAST[kind]), shape, mm
    except Exception:
        mm.close()
        raise


class StreetShapes:
    """Street geometry per line_ref, from the official GTFS shapes.

    A stdlib port of the reader half of apps/buses/gtfs_feed.py
    (StreetShapes.path / between / segment); keep the two in step."""

    def __init__(self, directory: Path, arrays: dict, meta: dict, mmaps: list):
        self.directory = directory
        self.meta = meta
        self._route_ids = arrays["route_ids"]
        self._route_shape = arrays["route_shape"]
        self._offsets = arrays["shape_offsets"]
        self._coords = arrays["coords"]  # flat [lon, lat, lon, lat, ...]
        self._dist = arrays["dist"]
        self._mmaps = mmaps  # kept alive for the views above

    @classmethod
    def load(cls, directory) -> StreetShapes | None:
        directory = Path(directory)
        if not all((directory / name).is_file() for name in _FILES):
            return None
        mmaps = []
        try:
            arrays, shapes = {}, {}
            for name in ("route_ids", "route_shape", "shape_offsets", "coords", "dist"):
                arrays[name], shapes[name], mm = _read_npy(directory / f"{name}.npy")
                mmaps.append(mm)
            if shapes["coords"][1:] != (2,) or len(arrays["coords"]) != 2 * len(arrays["dist"]):
                raise ValueError("coords/dist disagree")
            if not (len(arrays["route_ids"]) == len(arrays["route_shape"])
                    and len(arrays["shape_offsets"]) >= 1):
                raise ValueError("route index disagree")
            meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
            return cls(directory, arrays, meta if isinstance(meta, dict) else {}, mmaps)
        except (OSError, ValueError, SyntaxError, MemoryError):
            for mm in mmaps:
                mm.close()
            return None

    @property
    def routes(self) -> int:
        return len(self._route_ids)

    @property
    def version(self) -> str:
        return str(self.meta.get("version") or "")

    def _span(self, line_ref) -> tuple[int, int] | None:
        try:
            rid = int(line_ref)
        except (TypeError, ValueError):
            return None
        i = bisect.bisect_left(self._route_ids, rid)
        if i >= len(self._route_ids) or int(self._route_ids[i]) != rid:
            return None
        s = int(self._route_shape[i])
        if not 0 <= s < len(self._offsets) - 1:
            return None
        start, end = int(self._offsets[s]), int(self._offsets[s + 1])
        if end - start < 2 or end > len(self._dist):
            return None
        return start, end

    def has(self, line_ref) -> bool:
        return self._span(line_ref) is not None

    def path(self, line_ref) -> list[list[float]] | None:
        """[[lon, lat], ...] following the streets, or None if unknown."""
        span = self._span(line_ref)
        if span is None:
            return None
        coords = self._coords
        return [[round(float(coords[2 * i]), 6), round(float(coords[2 * i + 1]), 6)]
                for i in range(span[0], span[1])]

    def length_m(self, line_ref) -> float | None:
        span = self._span(line_ref)
        return None if span is None else float(self._dist[span[1] - 1])

    def _points(self, span) -> tuple[list, list]:
        coords = self._coords
        pts = [(float(coords[2 * i]), float(coords[2 * i + 1]))
               for i in range(span[0], span[1])]
        return pts, [float(self._dist[i]) for i in range(span[0], span[1])]

    @staticmethod
    def _project(pts, dist, lat, lon):
        """(metres off the line, metres along it) of a point's nearest
        place on the polyline. Flat-earth, fine at city scale."""
        kx = 111_320.0 * math.cos(math.radians(lat))
        ky = 110_574.0
        best_off, best_along = math.inf, 0.0
        for i in range(len(pts) - 1):
            ax, ay = (pts[i][0] - lon) * kx, (pts[i][1] - lat) * ky
            dx = (pts[i + 1][0] - pts[i][0]) * kx
            dy = (pts[i + 1][1] - pts[i][1]) * ky
            seg2 = dx * dx + dy * dy
            t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
            off = math.hypot(ax + t * dx, ay + t * dy)
            if off < best_off:
                best_off = off
                best_along = dist[i] + t * (dist[i + 1] - dist[i])
        return best_off, best_along

    def between(self, line_ref, a, b, max_off_m: float = 60.0):
        """The street path from point a to point b ((lat, lon) each)
        along a route, sliced between the stops.

        None when either point is not on the route, or the cut looks
        wrong (much longer than the straight distance), so callers
        label the geometry missing instead of drawing a guess."""
        span = self._span(line_ref)
        if span is None:
            return None
        pts, dist = self._points(span)
        off_a, m_a = self._project(pts, dist, a[0], a[1])
        if off_a > max_off_m:
            return None
        # b must come after a along the route (a loop route passes a
        # stop twice; the later pass is the one the trip is on).
        off_b, m_b = math.inf, None
        kx = 111_320.0 * math.cos(math.radians(b[0]))
        ky = 110_574.0
        for i in range(len(pts) - 1):
            ax, ay = (pts[i][0] - b[1]) * kx, (pts[i][1] - b[0]) * ky
            dx = (pts[i + 1][0] - pts[i][0]) * kx
            dy = (pts[i + 1][1] - pts[i][1]) * ky
            seg2 = dx * dx + dy * dy
            t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
            along = dist[i] + t * (dist[i + 1] - dist[i])
            if along < m_a - 5:
                continue
            off = math.hypot(ax + t * dx, ay + t * dy)
            if off < off_b:
                off_b, m_b = off, along
        if m_b is None or off_b > max_off_m:
            return None
        straight = math.hypot((b[1] - a[1]) * 111_320.0 * math.cos(math.radians(a[0])),
                              (b[0] - a[0]) * 110_574.0)
        if m_b - m_a > 3 * straight + 400:
            return None
        return self._segment(pts, dist, m_a, m_b)

    @staticmethod
    def _segment(pts, dist, lo, hi):
        if hi - lo < 1 or lo > dist[-1] + 50:
            return None
        hi = min(hi, dist[-1])

        def at(m):
            i = bisect.bisect_left(dist, m)
            if i == 0:
                return pts[0]
            if i >= len(dist):
                return pts[-1]
            span = dist[i] - dist[i - 1]
            t = 0.0 if span == 0 else (m - dist[i - 1]) / span
            return (pts[i - 1][0] + t * (pts[i][0] - pts[i - 1][0]),
                    pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]))

        out = [at(lo)] + [p for p, d in zip(pts, dist) if lo < d < hi] + [at(hi)]
        return [[round(x, 6), round(y, 6)] for x, y in out]


def candidate_dirs(base_dir=None) -> list[Path]:
    """Store locations in preference order (see the module docstring)."""
    here = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent
    dirs = []
    env = os.environ.get("GTFS_SHAPES_DIR", "").strip()
    if env:
        dirs.append(Path(env).expanduser())
    dirs += [
        here / "data" / "gtfs",
        here.parent / "buses" / "data" / "gtfs",
        here.parent / "funwithdata" / "apps" / "buses" / "data" / "gtfs",
        Path.home() / "funwithdata" / "apps" / "buses" / "data" / "gtfs",
    ]
    seen, out = set(), []
    for d in dirs:
        if str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out


_lock = threading.Lock()
_cached: StreetShapes | None = None
_cached_stamp: tuple | None = None  # (dir, meta mtime) the cache was built from
_checked_at = 0.0
_RECHECK_S = 60.0  # a missing/changed store is re-probed at most this often


def street_shapes(base_dir=None) -> StreetShapes | None:
    """The loaded store, or None when no complete store is on disk.

    Cached in-process; the meta.json stamp is re-checked once a minute
    so the buses app's daily rebuild is picked up without a restart,
    and a store that appears later starts being used."""
    global _cached, _cached_stamp, _checked_at
    now = time.monotonic()
    with _lock:
        if _cached_stamp is not None and now - _checked_at < _RECHECK_S:
            return _cached
        _checked_at = now
        for directory in candidate_dirs(base_dir):
            try:
                stamp = (str(directory), (directory / "meta.json").stat().st_mtime)
            except OSError:
                continue
            if stamp == _cached_stamp:
                return _cached
            loaded = StreetShapes.load(directory)
            if loaded is not None:
                _cached, _cached_stamp = loaded, stamp
                return _cached
        _cached, _cached_stamp = None, (None, None)
        return None


def reset_cache() -> None:
    """Forget the cached store (tests point GTFS_SHAPES_DIR elsewhere)."""
    global _cached, _cached_stamp, _checked_at
    with _lock:
        _cached, _cached_stamp, _checked_at = None, None, 0.0
