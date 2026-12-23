"""The keeper of slow answers: it serves what it has while newer figures are collected, and never
replaces a complete answer with a partial one."""

from __future__ import annotations

import threading
import time

import pytest
from app.refresh import Keeper


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def wait_for(check):
    for _ in range(200):
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def keeper(build, clock, directory=None):
    return Keeper(build, ttl=100, retry=10, max_stale=1000, directory=directory, clock=clock)


def test_a_fresh_answer_is_built_once_even_for_callers_that_arrive_together():
    calls, clock = [], Clock()

    def build(key):
        calls.append(key)
        time.sleep(0.05)
        return {"n": len(calls)}, False

    k = keeper(build, clock)
    threads = [threading.Thread(target=k.get, args=("beef",)) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert k.get("beef")["n"] == 1 and calls == ["beef"]


def test_an_old_answer_is_served_at_once_and_replaced_behind_it():
    calls, clock = [], Clock()

    def build(key):
        calls.append(key)
        return {"n": len(calls)}, False

    k = keeper(build, clock)
    k.get("beef")
    clock.now += 200
    old = k.get("beef")
    assert old["n"] == 1 and old["refreshing"] is True
    wait_for(lambda: k.get("beef")["n"] == 2)


def test_a_partial_or_failed_rebuild_keeps_the_complete_answer():
    results = [({"n": 1}, False), ({"n": 2}, True)]
    clock, calls = Clock(), []

    def build(key):
        calls.append(key)
        if not results:
            raise RuntimeError("upstream down")
        return results.pop(0)

    k = keeper(build, clock)
    k.get("beef")
    for expected in (2, 3):
        clock.now += 200
        assert k.get("beef")["n"] == 1
        wait_for(lambda expected=expected: len(calls) == expected and not k.busy("beef"))
        assert k.get("beef")["n"] == 1
    assert len(calls) == 3


def test_a_first_failure_is_raised_and_a_first_partial_answer_is_marked():
    clock = Clock()

    def boom(key):
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        keeper(boom, clock).get("beef")
    assert keeper(lambda key: ({"n": 1}, True), clock).get("beef")["partial"] is True


def test_the_answer_survives_a_restart_and_a_damaged_file_is_ignored(tmp_path):
    clock = Clock()
    keeper(lambda key: ({"n": 1}, False), clock, tmp_path).get("beef")

    def never(key):
        raise AssertionError("should not build")

    assert keeper(never, clock, tmp_path).get("beef")["n"] == 1
    (tmp_path / "beef.json").write_text("{broken")
    assert keeper(lambda key: ({"n": 2}, False), clock, tmp_path).get("beef")["n"] == 2
    clock.now += 5000  # too old to show at all
    assert keeper(lambda key: ({"n": 3}, False), clock, tmp_path).get("beef")["n"] == 3
