"""Saved reference payloads must carry the fields the tables read by name."""

from data_processor import ROUTE_FIELDS, STOP_FIELDS, missing_fields


def test_complete_payload_has_nothing_missing():
    row = {f: 1 for f in ROUTE_FIELDS}
    assert missing_fields([row, row], ROUTE_FIELDS) == []


def test_missing_key_is_reported():
    row = {f: 1 for f in STOP_FIELDS if f != "lat"}
    assert missing_fields([row], STOP_FIELDS) == ["lat"]


def test_empty_payload_is_not_a_contract_failure():
    assert missing_fields([], STOP_FIELDS) == []
