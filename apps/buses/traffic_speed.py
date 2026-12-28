"""
Traffic speed from buses (prototype).

Buses already report how fast they move (`velocity` in the Stride live feed). Put
enough of them together and their speeds say something about the traffic on the
streets they are on.

Two things here:

    * `speed_grid` – a coarse grid over an area, each cell carrying the median speed
      of the moving buses seen in it (cells with too few buses are left out).
    * `route_congestion` – how much slower buses on a line are moving than its
      timetable expects, as a multiplier on the scheduled ride time.

This is a prototype signal, not a road-traffic feed: a bus stopped at a stop or a
red light is counted as stopped, buses report about once a minute, and coverage
is only as good as the number of buses on the road.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SPEED_GRID_M = 300  # side of a grid cell
MIN_BUSES_PER_CELL = 3  # fewer moving buses than this say nothing reliable
MOVING_MIN_KMH = 3.0  # below this a bus is stopped, not traffic
MAX_CONGESTION_FACTOR = 1.8  # never add more than 80% to a ride's scheduled time
MIN_CONGESTION_FACTOR = 1.08  # slower than this is noise


def speed_colour(kmh: float) -> list[int]:
    """Solid canonical colour for a median speed: slow/congested red,
    amber in between, fast/free-flow green. Alpha always 255."""
    if kmh >= 30:
        return [15, 122, 69, 255]  # #0f7a45 fast = green
    if kmh >= 15:
        f = (kmh - 15) / 15  # amber #f2c14e -> light green #8cc63f
        return [
            int(242 + (140 - 242) * f),
            int(193 + (198 - 193) * f),
            int(78 + (63 - 78) * f),
            255,
        ]
    return [214, 59, 59, 255]  # #d63b3b slow = red


def speed_grid(
    buses: pd.DataFrame,
    cell_m: float = SPEED_GRID_M,
    min_buses: int = MIN_BUSES_PER_CELL,
) -> pd.DataFrame:
    """Median moving-bus speed per grid cell.

    `buses` is one row per vehicle (latest ping) with lat, lon, velocity. Returns
    columns: lat, lon (cell centre), kmh (median), n (buses), color ([r,g,b,a])."""
    cols = ["lat", "lon", "kmh", "n", "color"]
    need = {"lat", "lon", "velocity"}
    if buses.empty or not need.issubset(buses.columns):
        return pd.DataFrame(columns=cols)
    v = pd.to_numeric(buses["velocity"], errors="coerce")
    df = buses.assign(velocity=v).dropna(subset=["lat", "lon", "velocity"])
    df = df[df["velocity"] >= MOVING_MIN_KMH]
    if df.empty:
        return pd.DataFrame(columns=cols)
    lat0 = float(df["lat"].median())
    dy = cell_m / 110_574.0
    dx = cell_m / (111_320.0 * math.cos(math.radians(lat0)))
    ci = np.floor(df["lat"].to_numpy() / dy).astype(np.int64)
    cj = np.floor(df["lon"].to_numpy() / dx).astype(np.int64)
    key = ci * 1_000_000 + cj
    out = (
        df.assign(_key=key)
        .groupby("_key")
        .agg(
            kmh=("velocity", "median"),
            n=("velocity", "size"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
        )
        .reset_index(drop=True)
    )
    out = out[out["n"] >= min_buses].reset_index(drop=True)
    if out.empty:
        return pd.DataFrame(columns=cols)
    out["kmh"] = out["kmh"].round(0)
    out["color"] = [speed_colour(float(v)) for v in out["kmh"]]
    return out[cols]


def route_congestion(pings: pd.DataFrame, scheduled_kmh: float) -> tuple[float, float, int] | None:
    """How much slower buses on a line are moving than its timetable expects.

    `pings` are the line's recent pings (with velocity, recorded_at_time); each bus's
    latest moving report is used. `scheduled_kmh` is the ride's average speed by the
    timetable. Returns (factor, observed_kmh, buses) — factor > 1 means slower than
    scheduled — or None when there are too few moving buses to tell."""
    need = {"velocity", "recorded_at_time"}
    if pings.empty or not need.issubset(pings.columns) or scheduled_kmh <= 0:
        return None
    vehicle_col = "vehicle" if "vehicle" in pings.columns else "siri_ride__vehicle_ref"
    df = pings.assign(_v=pd.to_numeric(pings["velocity"], errors="coerce")).dropna(subset=["_v"])
    df = df.sort_values("recorded_at_time").drop_duplicates(vehicle_col, keep="last")
    df = df[df["_v"] >= MOVING_MIN_KMH]
    if len(df) < 2:
        return None
    observed = float(df["_v"].median())
    if observed <= 0:
        return None
    factor = min(MAX_CONGESTION_FACTOR, max(1.0, scheduled_kmh / observed))
    return factor, observed, int(len(df))
