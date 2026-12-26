"""Worldwide aircraft snapshot from the OpenSky Network, shared by the radar apps.

adsb.lol only answers within 250 NM of a point. OpenSky returns every aircraft in the
world in one call, but anonymous clients get 400 credits a day per IP address and a
worldwide snapshot costs 4. So the snapshot is fetched at most once every 15 minutes
(96 snapshots, 384 credits a day), on demand: whichever app is being viewed refreshes
the shared file when it is old. A lock file and an "attempt" stamp keep the flights
and planes apps from both fetching, and stop retries after a refused request.

The planes and flights apps both import this module as ``sky.world_feed`` (their own
world_feed.py files are aliases), so the snapshot, lock and attempt stamp are shared.

Fetch once:  python3.11 -m sky.world_feed
Read:        world_feed.load()  ->  (aircraft as dicts with adsb.lol field names, fetched_at)
"""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

URL = "https://opensky-network.org/api/states/all"
PATH = Path(
    os.environ.get("WORLD_AIRCRAFT_FILE", Path.home() / "funwithdata-data" / "world_aircraft.json")
)
LOCK = PATH.with_suffix(".lock")
ATTEMPT = PATH.with_suffix(".attempt")  # touched before every fetch, successful or not
MAX_AGE_S = 15 * 60
MIN_AIRCRAFT = 1000  # a worldwide snapshot normally holds many thousands; far fewer is a fault
MAX_FEED_AGE_S = 30 * 60  # the payload's own clock, not ours: older than this is not live
USER_AGENT = "funwithdata-flight-radar/1.0"
FIELDS = ["hex", "flight", "lat", "lon", "alt_baro", "gs", "track", "country"]
M_TO_FT = 3.28084
MS_TO_KT = 1.943844

_refreshing = threading.Lock()


def compact(payload: dict) -> list[list]:
    """One short row per aircraft with a position, in the order of ``FIELDS``.

    OpenSky state vectors are lists: icao24, callsign, origin country, time_position,
    last_contact, longitude, latitude, baro altitude (m), on_ground, velocity (m/s),
    true track, vertical rate, sensors, geo altitude (m), ...
    Aircraft on the ground get altitude ``"ground"``, as adsb.lol does.
    """
    rows = []
    for s in payload.get("states") or []:
        if not isinstance(s, list) or len(s) < 11 or s[5] is None or s[6] is None:
            continue
        # Positional vectors: a drifted or swapped field must drop the row, not
        # crash the refresh or put an aircraft at an impossible place.
        if not all(isinstance(v, (int, float)) and v == v for v in (s[5], s[6])):
            continue
        if not (-90 <= s[6] <= 90 and -180 <= s[5] <= 180):
            continue
        altitude_m = s[7] if s[7] is not None else (s[13] if len(s) > 13 else None)
        if s[8]:
            altitude = "ground"
        elif altitude_m is not None:
            altitude = round(altitude_m * M_TO_FT)
        else:
            altitude = None
        rows.append(
            [
                str(s[0] or "").lower(),
                str(s[1] or "").strip(),
                round(s[6], 4),
                round(s[5], 4),
                altitude,
                round(s[9] * MS_TO_KT) if s[9] is not None else None,
                round(s[10]) if s[10] is not None else None,
                s[2] or "",
            ]
        )
    return rows


def write(rows: list[list], feed_time: int | None, path: Path = PATH) -> None:
    """Replace the snapshot file in one step, so readers never see half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "source": "OpenSky Network",
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "feed_time": feed_time,
        "fields": FIELDS,
        "aircraft": rows,
    }
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    os.replace(tmp, path)


def load(path: Path = PATH) -> tuple[list[dict], str | None]:
    """Aircraft with adsb.lol field names, and when the snapshot was taken (UTC ISO).

    Empty if no snapshot has been written yet.
    """
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return [], None
    fields = doc.get("fields") or FIELDS
    return [dict(zip(fields, row, strict=False)) for row in doc.get("aircraft", [])], doc.get(
        "fetched_at"
    )


def fetch_and_write() -> str:
    """One OpenSky call. Returns a log line; the old file is kept if the call fails."""
    req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.load(resp)
            remaining = resp.headers.get("X-Rate-Limit-Remaining")
    except urllib.error.HTTPError as exc:
        return f"OpenSky HTTP {exc.code}; keeping the last snapshot"
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return f"OpenSky failed: {exc}; keeping the last snapshot"
    if not isinstance(payload, dict) or not isinstance(payload.get("states"), list):
        return "OpenSky answer had no states list; keeping the last snapshot"
    feed_time = payload.get("time")
    if isinstance(feed_time, (int, float)):
        age = time.time() - feed_time
        if age > MAX_FEED_AGE_S or age < -300:
            return f"OpenSky snapshot is {age:.0f}s old by its own clock; keeping the last one"
    rows = compact(payload)
    if len(rows) < MIN_AIRCRAFT:
        # An empty or gutted answer must not replace a good snapshot and then
        # read as a fresh, empty sky.
        return f"OpenSky gave only {len(rows)} aircraft; keeping the last snapshot"
    write(rows, feed_time)
    return f"wrote {len(rows)} aircraft; credits left today: {remaining}"


def _age_s(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return float("inf")


def ensure_fresh(max_age_s: float = MAX_AGE_S) -> str | None:
    """Fetch a new snapshot if nobody has tried for ``max_age_s``. Safe across processes.

    Returns the log line of a fetch, or None when no fetch was due or another
    process is already fetching.
    """
    if _age_s(ATTEMPT) < max_age_s:
        return None
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        if _age_s(ATTEMPT) < max_age_s:  # another process fetched while we waited
            return None
        ATTEMPT.touch()
        return fetch_and_write()


def refresh_in_background(log=print) -> None:
    """Start ``ensure_fresh`` on a thread, so a page never waits for OpenSky."""
    if not _refreshing.acquire(blocking=False):
        return

    def run() -> None:
        try:
            line = ensure_fresh()
            if line:
                log(f"world snapshot: {line}")
        finally:
            _refreshing.release()

    threading.Thread(target=run, name="world-snapshot", daemon=True).start()


def main() -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {fetch_and_write()}")


if __name__ == "__main__":
    main()
