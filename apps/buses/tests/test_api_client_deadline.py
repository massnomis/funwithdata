"""Stride deadline + circuit breaker: a slow/down upstream fails fast.

No network: the session is replaced with a fake. These tests fail on the old
client, which retried five times at 45s per attempt with no total deadline
and no circuit breaker.
"""

import time

import pytest
import requests
from api_client import StrideClient, StrideServerError, StrideTimeoutError


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.reason = "fake"
        self.ok = status_code < 400
        self._payload = [] if payload is None else payload
        self.text = ""

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append(timeout)
        outcome = self.outcomes.pop(0) if self.outcomes else FakeResponse()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client_with(outcomes, **kw):
    client = StrideClient(**kw)
    client._session = FakeSession(outcomes)
    return client


def test_attempt_timeout_is_capped_by_total_deadline():
    client = client_with([FakeResponse()], timeout=45, deadline=5)
    assert client.get("x/list") == []
    connect, read = client._session.calls[0]
    assert read <= 5
    assert connect <= 3


def test_retries_stop_at_deadline_not_after_five_long_attempts():
    slow = [requests.exceptions.ReadTimeout()] * 10
    client = client_with(slow, timeout=0.05, deadline=0.2)
    started = time.monotonic()
    with pytest.raises(StrideTimeoutError):
        client.get("x/list")
    assert time.monotonic() - started < 2
    assert len(client._session.calls) <= 3


def test_server_errors_retry_twice_then_fail():
    client = client_with([FakeResponse(503)] * 10, deadline=5)
    with pytest.raises(StrideServerError):
        client.get("x/list")
    assert len(client._session.calls) == 3


def test_circuit_opens_after_repeated_failures_and_fails_fast():
    client = client_with([FakeResponse(503)] * 50, deadline=5, circuit_failures=2, circuit_open_sec=60)
    for _ in range(2):
        with pytest.raises(StrideServerError):
            client.get("x/list")
    calls_before = len(client._session.calls)
    started = time.monotonic()
    with pytest.raises(StrideServerError, match="pausing calls"):
        client.get("x/list")
    assert time.monotonic() - started < 0.5
    assert len(client._session.calls) == calls_before  # upstream not touched


def test_circuit_half_open_trial_success_closes_it():
    client = client_with(
        [FakeResponse(503)] * 3 + [FakeResponse(payload=[{"id": 1}]), FakeResponse(payload=[{"id": 2}])],
        deadline=5, circuit_failures=1, circuit_open_sec=0.05,
    )
    with pytest.raises(StrideServerError):
        client.get("x/list")
    time.sleep(0.06)
    assert client.get("x/list") == [{"id": 1}]  # the trial call
    assert client.get("x/list") == [{"id": 2}]  # closed again


def test_list_all_has_its_own_deadline():
    client = client_with([FakeResponse(payload=[{"n": 1}])] * 50, deadline=5)
    with pytest.raises(StrideTimeoutError, match="list deadline"):
        client.list_all("x/list", page_size=1, deadline=0)
