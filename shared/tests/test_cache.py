from shared.cache import Cache, MemoryCache


def test_memory_cache_roundtrip_and_expiry():
    mem = MemoryCache(max_items=2)
    mem.set("a", {"x": 1})
    assert mem.get("a") == {"x": 1}
    mem.set("dead", 1, ttl=-1)  # already expired
    assert mem.get("dead") is None
    mem.set("b", 2)
    mem.set("c", 3)  # evicts the least recently used
    assert mem.get("a") is None and mem.get("c") == 3


def test_redis_down_falls_back_to_memory_without_raising():
    cache = Cache(redis_url="redis://127.0.0.1:1/0")  # nothing listens on port 1
    cache.set("k", [1, 2, 3], ttl=60)
    assert cache.get("k") == [1, 2, 3]
    assert cache.redis_up is False
    assert cache.get("missing") is None


def test_corrupt_redis_value_is_a_miss_not_a_crash():
    class FakeRedis:
        def __init__(self):
            self.deleted = []

        def get(self, key):
            return b"not json{"

        def delete(self, key):
            self.deleted.append(key)

    fake = FakeRedis()
    cache = Cache(client=fake)
    assert cache.get("k") is None
    assert fake.deleted == ["fw:k"]
