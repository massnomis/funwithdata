"""
Data transformation layer.

Pure functions that turn Stride API payloads into tidy pandas frames. No
Streamlit imports: callers do their own caching.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, NamedTuple

import numpy as np
import pandas as pd

from config import (
    ISRAEL_LAT_RANGE,
    ISRAEL_LON_RANGE,
    OPERATOR_NAMES_EN,
    SPEED_BANDS,
    VOLUME_RAMP,
    hex_to_rgb,
)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

class BBox(NamedTuple):
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    def as_api_params(self) -> dict[str, float]:
        """Stride uses suffix operators for ranges on lat/lon."""
        return {
            "lat__greater_or_equal": self.min_lat,
            "lat__lower_or_equal": self.max_lat,
            "lon__greater_or_equal": self.min_lon,
            "lon__lower_or_equal": self.max_lon,
        }

    def contains(self, lat: pd.Series, lon: pd.Series) -> pd.Series:
        return lat.between(self.min_lat, self.max_lat) & lon.between(self.min_lon, self.max_lon)


def haversine_bbox(lat: float, lon: float, radius_km: float) -> BBox:
    """Approximate lat/lon envelope around a point. Good enough for filtering."""
    lat_delta = radius_km / 111.0
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    lon_delta = abs(radius_km / (111.0 * cos_lat))
    return BBox(lat - lat_delta, lat + lat_delta, lon - lon_delta, lon + lon_delta)


# ---------------------------------------------------------------------------
# Operators and route names
# ---------------------------------------------------------------------------

def operator_label(ref: object, hebrew_name: object = None) -> str:
    """English operator name when we know it, else the feed's Hebrew name."""
    try:
        ref_int = int(ref)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        ref_int = None
    if ref_int in OPERATOR_NAMES_EN:
        return OPERATOR_NAMES_EN[ref_int]
    if isinstance(hebrew_name, str) and hebrew_name.strip():
        return hebrew_name.strip()
    return "Unknown operator"


# route_long_name looks like
#   "<origin stop>-<origin city><-><destination stop>-<destination city>-<direction><alternative>"
# e.g. "ת. מרכזית ירושלים/הורדה-ירושלים<->ת. רכבת תל אביב - סבידור/הורדה-תל אביב יפו-3#"
_DIRECTION_SUFFIX = re.compile(r"-\d+[#\w]*$")


def _split_stop_city(text: str) -> tuple[str, str]:
    text = text.strip()
    if "-" not in text:
        return text, ""
    stop, city = text.rsplit("-", 1)
    return stop.strip(), city.strip()


def split_route_long_name(name: object) -> tuple[str, str, str, str]:
    """→ (origin stop, origin city, destination stop, destination city)."""
    if not isinstance(name, str) or "<->" not in name:
        return (str(name or ""), "", "", "")
    origin, dest = name.split("<->", 1)
    dest = _DIRECTION_SUFFIX.sub("", dest.strip())
    return (*_split_stop_city(origin), *_split_stop_city(dest))


def _end_label(stop: str, city: str, other_city: str) -> str:
    """Short name for one end of a route: the city for intercity lines, else the stop."""
    if city and city != other_city:
        return city
    return stop or city


def build_routes_table(routes: list[dict]) -> pd.DataFrame:
    """Today's routes with parsed endpoints and an English operator name."""
    df = pd.DataFrame(routes)
    if df.empty:
        return df
    parts = pd.DataFrame(
        df["route_long_name"].map(split_route_long_name).tolist(),
        columns=["origin_stop", "origin_city", "dest_stop", "dest_city"],
        index=df.index,
    )
    df = pd.concat([df, parts], axis=1)
    df["to_label"] = [
        _end_label(s, c, oc) for s, c, oc in zip(df.dest_stop, df.dest_city, df.origin_city)
    ]
    df["from_label"] = [
        _end_label(s, c, dc) for s, c, dc in zip(df.origin_stop, df.origin_city, df.dest_city)
    ]
    df["operator"] = [operator_label(r, h) for r, h in zip(df["operator_ref"], df["agency_name"])]
    df["line_ref"] = pd.to_numeric(df["line_ref"], errors="coerce").astype("Int64")
    df["route_short_name"] = df["route_short_name"].astype(str)
    return df


# ---------------------------------------------------------------------------
# Live vehicle positions (SIRI)
# ---------------------------------------------------------------------------

SIRI_NUMERIC_COLS = ("lat", "lon", "bearing", "velocity")


def sanitize_siri(records: Iterable[dict] | pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Normalise raw SIRI records.

    * numeric coercion, drops rows without coordinates or outside Israel
    * drops rows timestamped in the future (the feed carries some 2037/2038 junk)
    * adds a stable `vehicle` id and de-duplicates (vehicle, timestamp)
    """
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if df.empty:
        return df

    for col in SIRI_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    df = df[df["lat"].between(*ISRAEL_LAT_RANGE) & df["lon"].between(*ISRAEL_LON_RANGE)]

    df["recorded_at_time"] = pd.to_datetime(df["recorded_at_time"], errors="coerce", utc=True)
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    df = df[df["recorded_at_time"].notna() & (df["recorded_at_time"] <= now + pd.Timedelta(minutes=2))]

    vehicle = df.get("siri_ride__vehicle_ref")
    ride = df.get("siri_ride__id")
    if vehicle is None:
        vehicle = pd.Series(pd.NA, index=df.index)
    fallback = ("ride-" + ride.astype(str)) if ride is not None else pd.Series("?", index=df.index)
    df["vehicle"] = vehicle.astype("string").fillna(fallback.astype("string"))

    df = df.sort_values("recorded_at_time").drop_duplicates(["vehicle", "recorded_at_time"], keep="last")
    return df.reset_index(drop=True)


def attach_route_info(siri: pd.DataFrame, routes: pd.DataFrame) -> pd.DataFrame:
    """Add line number, operator and destination to each SIRI ping via line_ref."""
    if siri.empty:
        return siri
    out = siri.copy()
    out["line_ref"] = pd.to_numeric(out.get("siri_route__line_ref"), errors="coerce").astype("Int64")

    wanted = ["id", "route_short_name", "operator", "to_label", "from_label",
              "route_long_name", "route_mkt", "route_direction"]
    if not routes.empty and "line_ref" in routes.columns:
        lookup = (
            routes.dropna(subset=["line_ref"])
            .drop_duplicates("line_ref", keep="last")
            .set_index("line_ref")[[c for c in wanted if c in routes.columns]]
            .rename(columns={"id": "gtfs_route_id"})
        )
        out = out.merge(lookup, left_on="line_ref", right_index=True, how="left")

    for col in ("gtfs_route_id", "route_short_name", "operator", "to_label", "from_label",
                "route_long_name", "route_mkt", "route_direction"):
        if col not in out.columns:
            out[col] = pd.NA

    op_ref = out.get("siri_route__operator_ref")
    missing_op = out["operator"].isna()
    if op_ref is not None and missing_op.any():
        out.loc[missing_op, "operator"] = op_ref[missing_op].map(operator_label)
    out["route_short_name"] = out["route_short_name"].fillna("?").astype(str)
    out["to_label"] = out["to_label"].fillna("")
    out["operator"] = out["operator"].fillna("Unknown operator")
    return out


def latest_per_vehicle(pings: pd.DataFrame) -> pd.DataFrame:
    """One row per vehicle: its most recent ping."""
    if pings.empty:
        return pings
    return (
        pings.sort_values("recorded_at_time")
        .drop_duplicates("vehicle", keep="last")
        .reset_index(drop=True)
    )


def speed_band_index(velocity: pd.Series) -> np.ndarray:
    """km/h → index into SPEED_BANDS."""
    v = pd.to_numeric(velocity, errors="coerce").fillna(0).clip(lower=0).to_numpy()
    uppers = [b.upper_kmh for b in SPEED_BANDS[:-1]]
    return np.searchsorted(uppers, v, side="right")


def speed_band_labels() -> list[str]:
    labels = []
    lower = 0
    for band in SPEED_BANDS:
        if math.isinf(band.upper_kmh):
            labels.append(f"{band.label} ({lower:g}+ km/h)")
        elif lower == 0:
            labels.append(f"{band.label} (under {band.upper_kmh:g} km/h)")
        else:
            labels.append(f"{band.label} ({lower:g}–{band.upper_kmh:g} km/h)")
        lower = band.upper_kmh
    return labels


def build_trails(pings: pd.DataFrame, start: pd.Timestamp) -> list[dict]:
    """Per-vehicle paths with timestamps (seconds since `start`) for a TripsLayer."""
    if pings.empty:
        return []
    df = pings.sort_values("recorded_at_time")
    seconds = (df["recorded_at_time"] - start).dt.total_seconds().round().astype(int)
    df = df.assign(_t=seconds)
    trails: list[dict] = []
    for vehicle, g in df.groupby("vehicle", sort=False):
        if len(g) < 2:
            continue
        trails.append({
            "vehicle": str(vehicle),
            "line_ref": None if pd.isna(g["line_ref"].iloc[-1]) else int(g["line_ref"].iloc[-1]),
            "path": g[["lon", "lat"]].to_numpy().round(6).tolist(),
            "timestamps": g["_t"].tolist(),
        })
    return trails


def humanize_age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s ago"
    minutes = seconds // 60
    return f"{minutes} min ago"


# ---------------------------------------------------------------------------
# Route shapes (stops in order for one ride)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RouteGeometry:
    ride_id: int
    path: list[list[float]]  # [[lon, lat], ...] in stop order
    stops: list[dict]        # one dict per stop

    @property
    def is_drawable(self) -> bool:
        return len(self.path) >= 2


def build_route_geometry(ride_id: int, ride_stops: list[dict]) -> RouteGeometry | None:
    """Path + stop list from `gtfs_ride_stops/list` output for one ride."""
    if not ride_stops:
        return None
    df = pd.DataFrame(ride_stops)
    df["lat"] = pd.to_numeric(df.get("gtfs_stop__lat"), errors="coerce")
    df["lon"] = pd.to_numeric(df.get("gtfs_stop__lon"), errors="coerce")
    df = df.dropna(subset=["lat", "lon"]).sort_values("stop_sequence")
    if df.empty:
        return None

    arrival = pd.to_datetime(df.get("arrival_time"), errors="coerce", utc=True)
    start = arrival.min()
    minutes = ((arrival - start).dt.total_seconds() / 60).round()

    stops = [
        {
            "seq": int(seq),
            "name": str(name or "Unnamed stop"),
            "city": str(city or ""),
            "code": str(code or ""),
            "minutes": None if pd.isna(m) else int(m),
            "coordinates": [round(float(lon), 6), round(float(lat), 6)],
        }
        for seq, name, city, code, m, lon, lat in zip(
            df["stop_sequence"], df.get("gtfs_stop__name"), df.get("gtfs_stop__city"),
            df.get("gtfs_stop__code"), minutes, df["lon"], df["lat"],
        )
    ]
    return RouteGeometry(ride_id=ride_id, path=[s["coordinates"] for s in stops], stops=stops)


# ---------------------------------------------------------------------------
# Corridors: how many scheduled buses run between neighbouring stops
# ---------------------------------------------------------------------------

def corridor_segments(ride_stops: pd.DataFrame, hours: float) -> pd.DataFrame:
    """Undirected stop-to-stop segments with scheduled buses per hour."""
    cols = ["gtfs_ride_id", "stop_sequence", "gtfs_stop_id", "lat", "lon", "name"]
    if ride_stops.empty or not set(cols).issubset(ride_stops.columns):
        return pd.DataFrame(columns=["a", "b", "path", "trips", "per_hour", "from_name", "to_name"])
    df = ride_stops[cols].sort_values(["gtfs_ride_id", "stop_sequence"])
    nxt = df.groupby("gtfs_ride_id").shift(-1)
    seg = df.assign(
        n_seq=nxt["stop_sequence"], n_stop=nxt["gtfs_stop_id"],
        n_lat=nxt["lat"], n_lon=nxt["lon"], n_name=nxt["name"],
    ).dropna(subset=["n_stop"])
    seg = seg[(seg["n_seq"] - seg["stop_sequence"]) == 1]
    if seg.empty:
        return pd.DataFrame(columns=["a", "b", "path", "trips", "per_hour", "from_name", "to_name"])

    seg = seg.assign(
        a=np.minimum(seg["gtfs_stop_id"], seg["n_stop"]).astype(int),
        b=np.maximum(seg["gtfs_stop_id"], seg["n_stop"]).astype(int),
    )
    grouped = (
        seg.groupby(["a", "b"])
        .agg(trips=("gtfs_ride_id", "nunique"),
             lat1=("lat", "first"), lon1=("lon", "first"),
             lat2=("n_lat", "first"), lon2=("n_lon", "first"),
             from_name=("name", "first"), to_name=("n_name", "first"))
        .reset_index()
    )
    grouped["per_hour"] = (grouped["trips"] / max(hours, 1e-9)).round(1)
    grouped["path"] = [
        [[round(a, 6), round(b, 6)], [round(c, 6), round(d, 6)]]
        for a, b, c, d in zip(grouped.lon1, grouped.lat1, grouped.lon2, grouped.lat2)
    ]
    return grouped.sort_values("trips", ascending=False).reset_index(drop=True)


def busiest_stops(ride_stops: pd.DataFrame, hours: float) -> pd.DataFrame:
    if ride_stops.empty:
        return pd.DataFrame(columns=["gtfs_stop_id", "name", "city", "trips", "per_hour"])
    out = (
        ride_stops.groupby("gtfs_stop_id")
        .agg(name=("name", "first"), city=("city", "first"), trips=("gtfs_ride_id", "nunique"),
             lat=("lat", "first"), lon=("lon", "first"))
        .reset_index()
        .sort_values("trips", ascending=False)
    )
    out["per_hour"] = (out["trips"] / max(hours, 1e-9)).round(1)
    return out.reset_index(drop=True)


def volume_colors(values: pd.Series) -> list[list[int]]:
    """Map values onto the sequential ramp (dim = few buses, bright = many)."""
    if values.empty:
        return []
    v = values.astype(float)
    lo, hi = v.min(), v.max()
    span = hi - lo if hi > lo else 1.0
    # Square-root scale: a few trunk corridors would otherwise wash everything else out.
    t = np.sqrt((v - lo) / span)
    idx = np.clip((t * (len(VOLUME_RAMP) - 1)).round().astype(int), 0, len(VOLUME_RAMP) - 1)
    return [hex_to_rgb(VOLUME_RAMP[i], 235) for i in idx]
