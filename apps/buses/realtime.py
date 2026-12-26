"""The Ministry of Transport's live feed (GTFS-Realtime): trip delays and service alerts.

The Ministry issues a developer key for this feed (its "special notices to developers" on
gov.il). Configure the planner with:

  MOT_GTFSRT_TRIP_UPDATES_URL  the trip-updates endpoint
  MOT_GTFSRT_ALERTS_URL        the service-alerts endpoint (optional)
  MOT_GTFSRT_API_KEY           the key
  MOT_GTFSRT_KEY_HEADER        the header the key goes in (default "x-api-key")

With no URL configured the planner says so and keeps its position-based estimates. Only the
standard GTFS-Realtime fields are read. The Ministry's own extensions are not used; protobuf
skips fields it does not know, so they do not break the read."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2 as rt

TIMEOUT_S = 10
CANCELED = rt.TripDescriptor.CANCELED
SKIPPED = rt.TripUpdate.StopTimeUpdate.SKIPPED


@dataclass(frozen=True)
class Config:
    trip_updates_url: str
    alerts_url: str
    api_key: str
    key_header: str

    @classmethod
    def from_env(cls, env=os.environ) -> Config | None:
        url = env.get("MOT_GTFSRT_TRIP_UPDATES_URL", "").strip()
        if not url:
            return None
        return cls(
            trip_updates_url=url,
            alerts_url=env.get("MOT_GTFSRT_ALERTS_URL", "").strip(),
            api_key=env.get("MOT_GTFSRT_API_KEY", "").strip(),
            key_header=env.get("MOT_GTFSRT_KEY_HEADER", "x-api-key").strip() or "x-api-key",
        )


@dataclass(frozen=True)
class TripDelay:
    trip_id: str
    route_id: str
    cancelled: bool
    delay_s: dict[str, int] = field(default_factory=dict)  # stop_id -> seconds late
    skipped: frozenset = frozenset()  # stop_ids the bus will not serve


@dataclass(frozen=True)
class Alert:
    alert_id: str
    header: str
    description: str
    effect: str
    route_ids: frozenset
    stop_ids: frozenset
    trip_ids: frozenset
    active_from: int  # unix seconds, 0 = no start
    active_to: int  # unix seconds, 0 = no end


def fetch(url: str, api_key: str = "", key_header: str = "x-api-key") -> bytes:
    """The raw feed. Raises requests.RequestException when the feed cannot be reached."""
    headers = {"User-Agent": "stride-explorer/1.0 (live feed)"}
    if api_key:
        headers[key_header] = api_key
    response = requests.get(url, headers=headers, timeout=TIMEOUT_S)
    response.raise_for_status()
    return response.content


def _message(payload: bytes) -> rt.FeedMessage:
    message = rt.FeedMessage()
    message.ParseFromString(payload)
    return message


def parse_trip_updates(payload: bytes) -> dict[str, TripDelay]:
    """Delays by trip id. A trip the feed does not mention has no entry."""
    out: dict[str, TripDelay] = {}
    for entity in _message(payload).entity:
        if not entity.HasField("trip_update"):
            continue
        tu = entity.trip_update
        trip_id = tu.trip.trip_id
        if not trip_id:
            continue
        delays: dict[str, int] = {}
        skipped: set[str] = set()
        for stu in tu.stop_time_update:
            stop_id = stu.stop_id
            if stu.schedule_relationship == SKIPPED:
                skipped.add(stop_id)
                continue
            event = stu.arrival if stu.HasField("arrival") else stu.departure
            if event.HasField("delay") and stop_id and abs(int(event.delay)) <= 6 * 3600:
                delays[stop_id] = int(event.delay)
        out[trip_id] = TripDelay(
            trip_id=trip_id,
            route_id=tu.trip.route_id,
            cancelled=tu.trip.schedule_relationship == CANCELED,
            delay_s=delays,
            skipped=frozenset(skipped),
        )
    return out


def _effect_name(effect: int) -> str:
    try:
        return rt.Alert.Effect.Name(effect) if effect else ""
    except ValueError:  # an effect this protobuf build does not know yet
        return ""


def feed_age_s(payload: bytes, now: float | None = None) -> float | None:
    """Age of the feed by its own header clock; None when it carries none."""
    stamp = _message(payload).header.timestamp
    if not stamp:
        return None
    return (time.time() if now is None else now) - stamp


def _translated(text, languages=("he", "en")) -> str:
    """The text in the first language that has it: Hebrew, then English, then any."""
    if not text.translation:
        return ""
    for lang in languages:
        for t in text.translation:
            if t.language == lang and t.text:
                return t.text
    return text.translation[0].text


def _period(period) -> tuple[int, int]:
    return int(period.start), int(period.end)


def parse_alerts(payload: bytes) -> list[Alert]:
    out: list[Alert] = []
    for entity in _message(payload).entity:
        if not entity.HasField("alert"):
            continue
        al = entity.alert
        routes, stops, trips = set(), set(), set()
        for ie in al.informed_entity:
            if ie.route_id:
                routes.add(ie.route_id)
            if ie.stop_id:
                stops.add(ie.stop_id)
            if ie.HasField("trip") and ie.trip.trip_id:
                trips.add(ie.trip.trip_id)
        start, end = _period(al.active_period[0]) if al.active_period else (0, 0)
        out.append(
            Alert(
                alert_id=entity.id,
                header=_translated(al.header_text),
                description=_translated(al.description_text),
                effect=_effect_name(al.effect),
                route_ids=frozenset(routes),
                stop_ids=frozenset(stops),
                trip_ids=frozenset(trips),
                active_from=start,
                active_to=end,
            )
        )
    return out


def active(alert: Alert, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return (not alert.active_from or alert.active_from <= now) and (
        not alert.active_to or now <= alert.active_to
    )


def alerts_for(
    alerts: list[Alert],
    *,
    route_ids: set[str] = frozenset(),
    stop_ids: set[str] = frozenset(),
    trip_ids: set[str] = frozenset(),
    now: float | None = None,
) -> list[Alert]:
    """Active alerts that touch any of these routes, stops or trips."""
    return [
        a
        for a in alerts
        if active(a, now)
        and (
            a.route_ids & set(route_ids) or a.stop_ids & set(stop_ids) or a.trip_ids & set(trip_ids)
        )
    ]


@dataclass(frozen=True)
class Snapshot:
    """One read of the feed. `error` is set (and the rest empty) when it could not be read."""

    delays: dict[str, TripDelay]
    alerts: list[Alert]
    fetched_at: float
    error: str = ""


def snapshot(config: Config, now: float | None = None) -> Snapshot:
    """Read the configured feeds. Never raises: a failure comes back as `error` for the page to show."""
    now = time.time() if now is None else now
    try:
        raw = fetch(config.trip_updates_url, config.api_key, config.key_header)
        age = feed_age_s(raw, now)
        if age is not None and age > 600:
            return Snapshot({}, [], now, error=f"the live feed is {age / 60:.0f} minutes old")
        delays = parse_trip_updates(raw)
        alerts = (
            parse_alerts(fetch(config.alerts_url, config.api_key, config.key_header))
            if config.alerts_url
            else []
        )
    except requests.RequestException as exc:
        return Snapshot({}, [], now, error=f"the feed did not answer ({type(exc).__name__})")
    except DecodeError:
        return Snapshot({}, [], now, error="the feed did not decode as GTFS-Realtime")
    return Snapshot(delays, alerts, now)
