"""
Street geometry and English names from the Ministry of Transport's GTFS feed.

The Stride API has every stop and timetable, but not the shapes the buses
actually drive, nor English stop and city names. The official GTFS feed has
both. It is a 157 MB zip; we read only the three files we need (shapes,
trips, translations: about 65 MB) with HTTP range requests, and keep a
compact copy on disk:

    data/gtfs/route_ids.npy     line_ref (= GTFS route_id) of every route, sorted
    data/gtfs/route_shape.npy   index of each route's shape
    data/gtfs/shape_offsets.npy where each shape's points start in the arrays below
    data/gtfs/coords.npy        [lon, lat] of every point (float32, simplified to ~4 m)
    data/gtfs/dist.npy          metres along the shape at each point (float32)
    data/gtfs/names_en.json     Hebrew name → English name (stops, cities, operators)
    data/gtfs/meta.json         feed version, build time, counts

The same run also boils the national timetable down for today and tomorrow
(see gtfs_timetable.py), which the Busiest corridors page reads.

Run `python gtfs_feed.py` to build (it skips the work when nothing is
stale). The app runs it in a subprocess, so the large CSVs never sit in the
web server's memory. Nothing here imports Streamlit.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from config import DISK_CACHE_DIR

GTFS_URL = "https://gtfs.mot.gov.il/gtfsfiles/israel-public-transportation.zip"
OUT_DIR = os.path.join(DISK_CACHE_DIR, "gtfs")
SIMPLIFY_M = 4.0  # keep shapes within ~4 m of the original line
_BLOCK = 8 << 20


# ---------------------------------------------------------------------------
# Reading single files out of the remote zip
# ---------------------------------------------------------------------------


class _RemoteFile(io.RawIOBase):
    """A seekable, read-only view of a remote file, fetched in 8 MB ranges."""

    def __init__(self, url: str, session: requests.Session):
        self.url, self.pos, self._cache = url, 0, {}
        self.session = session
        head = session.head(url, timeout=60, allow_redirects=True)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self._cache:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            start = i * _BLOCK
            end = min(self.size, start + _BLOCK) - 1
            for attempt in range(4):
                try:
                    r = self.session.get(
                        self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=180
                    )
                    r.raise_for_status()
                    if len(r.content) != end - start + 1:
                        raise OSError("short range read")
                    self._cache[i] = r.content
                    break
                except (OSError, requests.RequestException):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        return self._cache[i]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            block = self._block(self.pos // _BLOCK)
            offset = self.pos % _BLOCK
            chunk = block[offset : offset + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def remote_version(session: requests.Session | None = None) -> str:
    """The feed's Last-Modified header (it is republished about once a day)."""
    s = session or requests.Session()
    head = s.head(GTFS_URL, timeout=60, allow_redirects=True)
    head.raise_for_status()
    return head.headers.get("Last-Modified") or head.headers.get("ETag") or ""


def _extract(names: list[str], dest: str, session: requests.Session) -> None:
    with zipfile.ZipFile(_RemoteFile(GTFS_URL, session)) as z:
        for name in names:
            with z.open(name) as src, open(os.path.join(dest, name), "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)


# ---------------------------------------------------------------------------
# Building the compact store
# ---------------------------------------------------------------------------


def _simplify_mask(x: np.ndarray, y: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas–Peucker on projected metres; True for points to keep."""
    n = len(x)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        px, py = x[a + 1 : b] - x[a], y[a + 1 : b] - y[a]
        length = math.hypot(dx, dy)
        if length == 0:
            dist = np.hypot(px, py)
        else:
            dist = np.abs(dx * py - dy * px) / length
        i = int(dist.argmax())
        if dist[i] > tolerance:
            mid = a + 1 + i
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    return keep


def _build_shapes(trips_csv: str, shapes_csv: str):
    trips = pd.read_csv(
        trips_csv,
        usecols=["route_id", "shape_id"],
        encoding="utf-8-sig",
        dtype={"route_id": "int64", "shape_id": "float64"},
    ).dropna()
    trips["shape_id"] = trips["shape_id"].astype("int64")
    # A route's most common shape stands for the route.
    rep = (
        trips.groupby(["route_id", "shape_id"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["route_id", "n"], ascending=[True, False])
        .drop_duplicates("route_id")
    )
    wanted = np.sort(rep["shape_id"].unique())

    pts = pd.read_csv(
        shapes_csv,
        encoding="utf-8-sig",
        dtype={
            "shape_id": "int64",
            "shape_pt_lat": "float64",
            "shape_pt_lon": "float64",
            "shape_pt_sequence": "int64",
        },
    )
    pts = pts[pts["shape_id"].isin(wanted)].sort_values(["shape_id", "shape_pt_sequence"])
    # Points outside Israel (or lat/lon swapped) are feed damage, not streets.
    pts = pts[pts["shape_pt_lat"].between(29.0, 33.6) & pts["shape_pt_lon"].between(34.0, 36.1)]
    sid = pts["shape_id"].to_numpy()
    lat = pts["shape_pt_lat"].to_numpy()
    lon = pts["shape_pt_lon"].to_numpy()
    del pts

    starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    ends = np.r_[starts[1:], len(sid)]
    shape_ids, offsets, coords, dists = [], [0], [], []
    for s, e in zip(starts, ends, strict=False):
        if e - s < 2:
            continue
        la, lo = lat[s:e], lon[s:e]
        kx = 111_320.0 * math.cos(math.radians(float(la.mean())))
        x, y = lo * kx, la * 110_574.0
        step = np.hypot(np.diff(x), np.diff(y))
        cum = np.r_[0.0, np.cumsum(step)]
        keep = _simplify_mask(x, y, SIMPLIFY_M)
        shape_ids.append(int(sid[s]))
        coords.append(np.column_stack([lo[keep], la[keep]]).astype(np.float32))
        dists.append(cum[keep].astype(np.float32))
        offsets.append(offsets[-1] + int(keep.sum()))

    index = {s: i for i, s in enumerate(shape_ids)}
    rep = rep[rep["shape_id"].isin(index)]
    route_ids = rep["route_id"].to_numpy(dtype=np.int64)
    order = np.argsort(route_ids)
    return {
        "route_ids": route_ids[order],
        "route_shape": rep["shape_id"].map(index).to_numpy(dtype=np.int32)[order],
        "shape_offsets": np.asarray(offsets, dtype=np.int64),
        "coords": np.concatenate(coords) if coords else np.zeros((0, 2), np.float32),
        "dist": np.concatenate(dists) if dists else np.zeros(0, np.float32),
    }


def _build_names(translations_csv: str) -> dict[str, str]:
    t = pd.read_csv(translations_csv, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    en = t[(t["lang"].str.upper() == "EN") & (t["translation"].str.strip() != "")]
    en = en.drop_duplicates("trans_id")
    return {
        k.strip(): v.strip()
        for k, v in zip(en["trans_id"], en["translation"], strict=False)
        if k.strip()
    }


def build(force: bool = False, out_dir: str = OUT_DIR) -> bool:
    """Refresh what changed: the shapes and names when the feed has a new
    version, and the timetable for today and tomorrow (gtfs_timetable) when
    either is missing or older than the feed. True when anything was written."""
    import gtfs_timetable  # here, not at the top: it imports this module's helpers

    session = requests.Session()
    session.headers["User-Agent"] = "stride-explorer/1.0 (shapes and names cache)"
    version = remote_version(session)
    meta = read_meta(out_dir)
    shapes_stale = force or meta.get("version") != version or not _complete(out_dir)
    days = gtfs_timetable.wanted_days() if force else gtfs_timetable.days_to_build(version)
    if not shapes_stale and not days:
        return False

    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    raw = tempfile.mkdtemp(prefix="gtfs-raw-", dir=parent)
    try:
        wanted = set(gtfs_timetable.SOURCE_FILES if days else ())
        if shapes_stale:
            wanted |= {"trips.txt", "shapes.txt", "translations.txt"}
        _extract(sorted(wanted), raw, session)
        if shapes_stale:
            _build_shape_store(raw, version, out_dir)
        if days:
            gtfs_timetable.build_days(raw, days, StreetShapes.load(out_dir), version)
        return True
    finally:
        shutil.rmtree(raw, ignore_errors=True)


def _check_plausible(arrays: dict, names: dict, old_meta: dict) -> None:
    """Refuse a gutted feed instead of swapping it over the good store.

    A renamed column or a blanked file (the Dec 2025 stop_desc case, one file
    over) otherwise builds happily, replaces everything, and reads as fresh.
    Floors are far below the real feed; the drop check catches slow gutting."""
    routes, points = len(arrays["route_ids"]), len(arrays["coords"])
    if routes < 100 or points < 1000 or len(names) < 100:
        raise ValueError(
            f"GTFS feed looks gutted: {routes} routes, {points} shape points, "
            f"{len(names)} English names; keeping the previous store"
        )
    for label, now, before in (
        ("routes", routes, old_meta.get("routes")),
        ("names", len(names), old_meta.get("names")),
    ):
        if before and now < 0.7 * before:
            raise ValueError(
                f"GTFS {label} fell from {before} to {now} in one feed; "
                "keeping the previous store"
            )


def _build_shape_store(raw: str, version: str, out_dir: str) -> None:
    parent = os.path.dirname(os.path.abspath(out_dir))
    work = tempfile.mkdtemp(prefix="gtfs-build-", dir=parent)
    try:
        t1 = time.time()
        arrays = _build_shapes(os.path.join(raw, "trips.txt"), os.path.join(raw, "shapes.txt"))
        names = _build_names(os.path.join(raw, "translations.txt"))
        _check_plausible(arrays, names, read_meta(out_dir))

        for name, arr in arrays.items():
            np.save(os.path.join(work, f"{name}.npy"), arr)
        with open(os.path.join(work, "names_en.json"), "w", encoding="utf-8") as f:
            json.dump(names, f, ensure_ascii=False)
        with open(os.path.join(work, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": version,
                    "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "routes": int(len(arrays["route_ids"])),
                    "shapes": int(len(arrays["shape_offsets"]) - 1),
                    "points": int(len(arrays["coords"])),
                    "names": len(names),
                    "build_s": round(time.time() - t1, 1),
                },
                f,
            )

        # Swap the new copy in.
        old = None
        if os.path.exists(out_dir):
            old = out_dir + ".old"
            shutil.rmtree(old, ignore_errors=True)
            os.replace(out_dir, old)
        os.replace(work, out_dir)
        if old:
            shutil.rmtree(old, ignore_errors=True)
    finally:
        if os.path.exists(work):
            shutil.rmtree(work, ignore_errors=True)


_FILES = (
    "route_ids.npy",
    "route_shape.npy",
    "shape_offsets.npy",
    "coords.npy",
    "dist.npy",
    "names_en.json",
    "meta.json",
)


def _complete(out_dir: str) -> bool:
    return all(os.path.exists(os.path.join(out_dir, f)) for f in _FILES)


def read_meta(out_dir: str = OUT_DIR) -> dict:
    try:
        with open(os.path.join(out_dir, "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Using the store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreetShapes:
    """Street geometry per line_ref, from the official GTFS shapes."""

    route_ids: np.ndarray
    route_shape: np.ndarray
    offsets: np.ndarray
    coords: np.ndarray
    dist: np.ndarray
    version: str

    @classmethod
    def load(cls, out_dir: str = OUT_DIR) -> StreetShapes | None:
        if not _complete(out_dir):
            return None
        arr = {
            n: np.load(os.path.join(out_dir, f"{n}.npy"), mmap_mode="r")
            for n in ("route_ids", "route_shape", "shape_offsets", "coords", "dist")
        }
        return cls(
            arr["route_ids"],
            arr["route_shape"],
            arr["shape_offsets"],
            arr["coords"],
            arr["dist"],
            read_meta(out_dir).get("version", ""),
        )

    def _span(self, line_ref: object) -> tuple[int, int] | None:
        try:
            rid = int(line_ref)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        i = int(np.searchsorted(self.route_ids, rid))
        if i >= len(self.route_ids) or int(self.route_ids[i]) != rid:
            return None
        s = int(self.route_shape[i])
        return int(self.offsets[s]), int(self.offsets[s + 1])

    def has(self, line_ref: object) -> bool:
        return self._span(line_ref) is not None

    def points(self, line_ref: object) -> np.ndarray | None:
        span = self._span(line_ref)
        return (
            None if span is None else np.asarray(self.coords[span[0] : span[1]], dtype=np.float64)
        )

    def path(self, line_ref: object) -> list[list[float]] | None:
        """[[lon, lat], ...] following the streets, or None if unknown."""
        pts = self.points(line_ref)
        return None if pts is None else np.round(pts, 6).tolist()

    def length_m(self, line_ref: object) -> float:
        """Length of the route along the streets (metres); NaN if unknown."""
        span = self._span(line_ref)
        if span is None or span[1] - span[0] < 2:
            return float("nan")
        return float(self.dist[span[1] - 1])

    def segment(self, line_ref: object, from_m: float, to_m: float) -> list[list[float]] | None:
        """The part of the route between two distances along it (metres)."""
        span = self._span(line_ref)
        if span is None or not (np.isfinite(from_m) and np.isfinite(to_m)):
            return None
        lo, hi = sorted((float(from_m), float(to_m)))
        pts = np.asarray(self.coords[span[0] : span[1]], dtype=np.float64)
        d = np.asarray(self.dist[span[0] : span[1]], dtype=np.float64)
        if hi - lo < 1 or lo > d[-1] + 50:
            return None
        hi = min(hi, float(d[-1]))
        inner = pts[(d > lo) & (d < hi)]
        start = np.array([np.interp(lo, d, pts[:, 0]), np.interp(lo, d, pts[:, 1])])
        end = np.array([np.interp(hi, d, pts[:, 0]), np.interp(hi, d, pts[:, 1])])
        out = np.vstack([start, inner, end])
        if from_m > to_m:
            out = out[::-1]
        return np.round(out, 6).tolist()

    @staticmethod
    def _project(
        pts: np.ndarray, d: np.ndarray, lat: float, lon: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """For each piece of the line: (metres from the point, metres along the route)."""
        kx = 111_320.0 * math.cos(math.radians(lat))
        x, y = (pts[:, 0] - lon) * kx, (pts[:, 1] - lat) * 110_574.0
        ax, ay, bx, by = x[:-1], y[:-1], x[1:], y[1:]
        dx, dy = bx - ax, by - ay
        seg2 = dx * dx + dy * dy
        with np.errstate(invalid="ignore", divide="ignore"):
            t = np.clip(np.where(seg2 > 0, -(ax * dx + ay * dy) / seg2, 0.0), 0, 1)
        off = np.hypot(ax + t * dx, ay + t * dy)
        along = d[:-1] + t * (d[1:] - d[:-1])
        return off, along

    def distance_km(self, line_ref: object, lat: float, lon: float) -> float:
        """Shortest distance from a point to the route's line (km); NaN if unknown."""
        span = self._span(line_ref)
        if span is None or span[1] - span[0] < 2:
            return float("nan")
        pts = np.asarray(self.coords[span[0] : span[1]], dtype=np.float64)
        d = np.asarray(self.dist[span[0] : span[1]], dtype=np.float64)
        off, _ = self._project(pts, d, lat, lon)
        return float(off.min()) / 1000

    def between(
        self,
        line_ref: object,
        a: tuple[float, float],
        b: tuple[float, float],
        max_off_m: float = 60.0,
    ) -> list[list[float]] | None:
        """The street path from point a to point b ((lat, lon) each) along a route.

        None when either point is not on the route, or the cut looks wrong
        (much longer than the straight distance), so callers can fall back."""
        span = self._span(line_ref)
        if span is None or span[1] - span[0] < 2:
            return None
        pts = np.asarray(self.coords[span[0] : span[1]], dtype=np.float64)
        d = np.asarray(self.dist[span[0] : span[1]], dtype=np.float64)
        off_a, along_a = self._project(pts, d, *a)
        i = int(off_a.argmin())
        if off_a[i] > max_off_m:
            return None
        m_a = float(along_a[i])
        off_b, along_b = self._project(pts, d, *b)
        later = along_b >= m_a - 5  # b comes after a along the route
        if not later.any():
            return None
        j = int(np.where(later, off_b, np.inf).argmin())
        if off_b[j] > max_off_m:
            return None
        m_b = float(along_b[j])
        straight = math.hypot(
            (b[1] - a[1]) * 111_320.0 * math.cos(math.radians(a[0])), (b[0] - a[0]) * 110_574.0
        )
        if m_b - m_a > 3 * straight + 400:
            return None
        return self.segment(line_ref, m_a, m_b)

    def snap(
        self, line_refs: object, lats: object, lons: object, max_off_m: float = 40.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Move each point onto the nearest part of its own line's street path.

        A point more than `max_off_m` from its line, or on a line with no shape,
        keeps its position. Returns (lats, lons, moved), where moved is True for
        the points that were snapped."""
        lat = np.asarray(lats, dtype=np.float64).copy()
        lon = np.asarray(lons, dtype=np.float64).copy()
        moved = np.zeros(len(lat), dtype=bool)
        groups: dict[int, list[int]] = {}
        for i, ref in enumerate(line_refs):  # type: ignore[arg-type]
            try:
                groups.setdefault(int(ref), []).append(i)  # type: ignore[arg-type]
            except (TypeError, ValueError):  # missing line ref (NA or NaN)
                continue
        for rid, idx in groups.items():
            span = self._span(rid)
            if span is None or span[1] - span[0] < 2:
                continue
            pts = np.asarray(self.coords[span[0] : span[1]], dtype=np.float64)
            rows = np.asarray(idx)
            off, s_lat, s_lon = _nearest_on_route(pts, lat[rows], lon[rows])
            near = rows[off <= max_off_m]
            keep = off <= max_off_m
            lat[near] = s_lat[keep]
            lon[near] = s_lon[keep]
            moved[near] = True
        return lat, lon, moved


def _nearest_on_route(
    pts: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point: its distance to the route polyline (m) and the nearest point on it.

    `pts` is the route as [lon, lat] rows. Works on all points at once, with one row per
    point and one column per segment of the route."""
    ky = 110_574.0  # metres per degree of latitude
    kx = 111_320.0 * np.cos(np.radians(lat))  # metres per degree of longitude, per point
    # Segment ends in metres, measured from each point.
    ax = (pts[:-1, 0][None, :] - lon[:, None]) * kx[:, None]
    ay = (pts[:-1, 1][None, :] - lat[:, None]) * ky
    dx = (pts[1:, 0][None, :] - lon[:, None]) * kx[:, None] - ax
    dy = (pts[1:, 1][None, :] - lat[:, None]) * ky - ay
    seg2 = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.clip(np.where(seg2 > 0, -(ax * dx + ay * dy) / seg2, 0.0), 0.0, 1.0)
    px, py = ax + t * dx, ay + t * dy
    off = np.hypot(px, py)
    best = off.argmin(axis=1)
    rows = np.arange(len(lat))
    return (
        off[rows, best],
        lat + py[rows, best] / ky,
        lon + px[rows, best] / kx,
    )


def load_names(out_dir: str = OUT_DIR) -> dict[str, str]:
    try:
        with open(os.path.join(out_dir, "names_en.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


if __name__ == "__main__":
    changed = build(force="--force" in sys.argv)
    print(json.dumps({"changed": changed, **read_meta()}))
