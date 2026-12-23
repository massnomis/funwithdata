"""Shared ?trip= links: good ones open, malformed or out-of-range ones are refused."""

import base64
import json

from modes import route_planner as rp


def _link(trip) -> str:
    return base64.urlsafe_b64encode(json.dumps(trip).encode("utf-8")).decode("ascii")


GOOD_PLACE = {"label": "Tel Aviv", "lat": 32.08, "lon": 34.78}


def test_round_trip_of_a_valid_trip():
    trip = {"a": GOOD_PLACE, "b": {"label": "Haifa", "lat": 32.79, "lon": 34.99}}
    assert rp._decode_trip(_link(trip)) == trip


def test_garbage_is_refused():
    assert rp._decode_trip("not base64 !!") is None
    assert rp._decode_trip(base64.urlsafe_b64encode(b"\xff\xfe").decode()) is None


def test_missing_side_is_refused():
    assert rp._decode_trip(_link({"a": GOOD_PLACE})) is None


def test_coordinates_outside_israel_are_refused():
    far = {"label": "x", "lat": 51.5, "lon": -0.1}
    assert rp._decode_trip(_link({"a": GOOD_PLACE, "b": far})) is None


def test_non_numeric_or_nan_coordinates_are_refused():
    assert (
        rp._decode_trip(_link({"a": GOOD_PLACE, "b": {"label": "x", "lat": "abc", "lon": 34.8}}))
        is None
    )
    assert (
        rp._decode_trip(
            _link({"a": GOOD_PLACE, "b": {"label": "x", "lat": float("nan"), "lon": 34.8}})
        )
        is None
    )


def test_overlong_label_is_refused():
    long = {"label": "x" * (rp._LABEL_MAX_CHARS + 1), "lat": 32.0, "lon": 34.8}
    assert rp._decode_trip(_link({"a": GOOD_PLACE, "b": long})) is None
