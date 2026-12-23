"""The shared TTL cache: memory stays bounded as the argument space grows."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402


def test_lock_map_is_bounded_by_cache_size():
    @data.cached(3600, maxsize=4)
    def square(n):
        return n * n

    for n in range(500):
        assert square(n) == n * n
    assert square.tracked_keys() <= 2 * 4 + 1


def test_cached_values_still_come_back_within_ttl():
    calls = []

    @data.cached(3600, maxsize=4)
    def fetch(n):
        calls.append(n)
        return n + 1

    assert fetch(1) == 2 and fetch(1) == 2
    assert calls == [1]
