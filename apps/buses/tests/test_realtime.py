"""The Ministry live feed: parsing trip delays and alerts, and matching them to the planner's trips."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import realtime  # noqa: E402
from google.transit import gtfs_realtime_pb2 as rt  # noqa: E402


def feed(*build):
    message = rt.FeedMessage()
    message.header.gtfs_realtime_version = "2.0"
    for n, fill in enumerate(build):
        entity = message.entity.add()
        entity.id = str(n)
        fill(entity)
    return message.SerializeToString()


def trip_update(trip_id, route_id="7", cancelled=False, stops=()):
    def fill(entity):
        tu = entity.trip_update
        tu.trip.trip_id = trip_id
        tu.trip.route_id = route_id
        if cancelled:
            tu.trip.schedule_relationship = rt.TripDescriptor.CANCELED
        for stop_id, delay, skipped in stops:
            stu = tu.stop_time_update.add()
            stu.stop_id = stop_id
            if skipped:
                stu.schedule_relationship = rt.TripUpdate.StopTimeUpdate.SKIPPED
            else:
                stu.arrival.delay = delay

    return fill


def alert(alert_id, *, route=None, stop=None, trip=None, he="הודעה", en="Notice", start=0, end=0):
    def fill(entity):
        al = entity.alert
        al.effect = rt.Alert.DETOUR
        for lang, text in (("he", he), ("en", en)):
            t = al.header_text.translation.add()
            t.language, t.text = lang, text
        if start or end:
            al.active_period.add(start=start, end=end)
        ie = al.informed_entity.add()
        if route:
            ie.route_id = route
        if stop:
            ie.stop_id = stop
        if trip:
            ie.trip.trip_id = trip

    return fill


def test_config_is_off_without_a_url():
    assert realtime.Config.from_env({}) is None
    assert realtime.Config.from_env({"MOT_GTFSRT_API_KEY": "k"}) is None


def test_config_reads_the_url_key_and_header():
    cfg = realtime.Config.from_env(
        {
            "MOT_GTFSRT_TRIP_UPDATES_URL": " https://example.test/tu ",
            "MOT_GTFSRT_API_KEY": "secret",
            "MOT_GTFSRT_KEY_HEADER": "",
        }
    )
    assert cfg.trip_updates_url == "https://example.test/tu"
    assert cfg.api_key == "secret" and cfg.key_header == "x-api-key" and cfg.alerts_url == ""


def test_trip_delays_by_stop_and_cancellations():
    payload = feed(
        trip_update("T1", stops=[("S1", 120, False), ("S2", 300, False)]),
        trip_update("T2", cancelled=True),
        trip_update("T3", stops=[("S1", 0, False), ("S9", 0, True)]),
    )
    delays = realtime.parse_trip_updates(payload)
    assert delays["T1"].delay_s == {"S1": 120, "S2": 300} and not delays["T1"].cancelled
    assert delays["T1"].route_id == "7"
    assert delays["T2"].cancelled
    assert delays["T3"].skipped == frozenset({"S9"}) and "S9" not in delays["T3"].delay_s
    assert "T4" not in delays


def test_an_empty_or_unrelated_feed_parses_to_nothing():
    assert realtime.parse_trip_updates(feed()) == {}
    assert realtime.parse_trip_updates(feed(alert("A1", route="7"))) == {}


def test_alerts_keep_hebrew_text_and_what_they_touch():
    payload = feed(alert("A1", route="7", stop="S1", trip="T1", he="סטייה", en="Detour"))
    (a,) = realtime.parse_alerts(payload)
    assert a.header == "סטייה" and a.effect == "DETOUR"
    assert a.route_ids == {"7"} and a.stop_ids == {"S1"} and a.trip_ids == {"T1"}


def test_alerts_fall_back_to_english_then_anything():
    def only_english(entity):
        t = entity.alert.header_text.translation.add()
        t.language, t.text = "en", "Only English"
        entity.alert.informed_entity.add().route_id = "7"

    (a,) = realtime.parse_alerts(feed(only_english))
    assert a.header == "Only English"


def test_alerts_match_routes_stops_and_trips_and_respect_their_period():
    now = 1_000
    payload = feed(
        alert("on_route", route="7", start=500, end=2_000),
        alert("on_stop", stop="S1"),
        alert("expired", route="7", start=0, end=900),
        alert("other", route="9"),
    )
    alerts = realtime.parse_alerts(payload)
    hits = realtime.alerts_for(alerts, route_ids={"7"}, stop_ids={"S1"}, now=now)
    assert sorted(a.alert_id for a in hits) == ["0", "1"]  # 'expired' ended; 'other' is elsewhere


def test_snapshot_reads_both_feeds(monkeypatch):
    payloads = {
        "https://example.test/tu": feed(trip_update("T1", stops=[("S1", 60, False)])),
        "https://example.test/al": feed(alert("A1", route="7")),
    }
    monkeypatch.setattr(realtime, "fetch", lambda url, key="", header="": payloads[url])
    cfg = realtime.Config("https://example.test/tu", "https://example.test/al", "k", "x-api-key")
    snap = realtime.snapshot(cfg, now=123.0)
    assert snap.error == "" and snap.fetched_at == 123.0
    assert snap.delays["T1"].delay_s == {"S1": 60}
    assert [a.alert_id for a in snap.alerts] == ["0"]


def test_snapshot_without_an_alerts_url_skips_alerts(monkeypatch):
    seen = []
    monkeypatch.setattr(
        realtime, "fetch", lambda url, key="", header="": seen.append(url) or feed()
    )
    snap = realtime.snapshot(realtime.Config("https://example.test/tu", "", "", "x-api-key"))
    assert seen == ["https://example.test/tu"] and snap.alerts == []


def test_snapshot_reports_a_failed_read_instead_of_raising(monkeypatch):
    import requests

    def down(url, key="", header=""):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(realtime, "fetch", down)
    snap = realtime.snapshot(realtime.Config("https://example.test/tu", "", "", "x-api-key"))
    assert snap.error.startswith("the feed did not answer") and snap.delays == {}


def test_snapshot_reports_a_feed_that_is_not_protobuf(monkeypatch):
    monkeypatch.setattr(realtime, "fetch", lambda url, key="", header="": b"<html>denied</html>")
    snap = realtime.snapshot(realtime.Config("https://example.test/tu", "", "", "x-api-key"))
    assert snap.error and "decode" in snap.error
