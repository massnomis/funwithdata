"""The B4 seam in bridge.ReadOnlyClient: file mode unchanged, shadow/core
answered by shared/stores.py, everything else still refused."""

from __future__ import annotations

import pytest
from app import bridge


class FakeAdapter:
    def __init__(self, mode, chains_doc=None, prices_doc=None, pipeline_doc=None):
        self._mode = mode
        self._chains = chains_doc
        self._prices = prices_doc
        self._pipeline = pipeline_doc
        self.calls = []

    def mode(self):
        return self._mode

    def chains(self, fallback):
        self.calls.append(("chains", fallback()))
        return self._chains, "core" if self._chains is not None else "none"

    def prices(self, barcode, fallback):
        self.calls.append(("prices", barcode, fallback()))
        return self._prices, "core" if self._prices is not None else "none"

    def fetched_at(self, key="directory"):
        return 1_700_000_000.0

    def pipeline(self):
        return self._pipeline


@pytest.fixture
def seam(monkeypatch):
    def put(adapter):
        monkeypatch.setattr(bridge, "_stores_adapter", adapter)
        monkeypatch.setattr(bridge, "_stores_adapter_tried", True)
        return bridge.ReadOnlyClient()

    return put


def test_file_mode_refuses_chains_and_pipeline(seam):
    client = seam(FakeAdapter("file", chains_doc=[{"chain": {}}]))
    with pytest.raises(Exception, match="Read-only"):
        client.chains(stores=True, stats=True)
    with pytest.raises(Exception, match="Read-only"):
        client.pipeline()


def test_no_adapter_refuses_chains(seam):
    client = seam(None)
    with pytest.raises(Exception, match="Read-only"):
        client.chains(stores=True, stats=True)


def test_core_mode_chains_come_from_adapter(seam):
    doc = [{"chain": {"id": "c1"}, "stores": []}]
    adapter = FakeAdapter("core", chains_doc=doc)
    assert seam(adapter).chains(stores=True, stats=True) is doc
    assert adapter.calls == [("chains", None)]  # stub cache has no chains.json


def test_core_mode_without_document_still_refuses(seam):
    client = seam(FakeAdapter("core", chains_doc=None))
    with pytest.raises(Exception, match="Read-only"):
        client.chains(stores=True, stats=True)


def test_core_mode_prices_come_from_adapter(seam, fake):
    put, data = fake
    echoes = []
    put(data, "note_disk_echo", lambda name, at: echoes.append((name, at)))
    doc = {"chainComparison": []}
    client = seam(FakeAdapter("core", prices_doc=doc))
    assert client.cross_chain(7290004131074) is doc
    # dated by core's fetch time, not by a file the answer did not come from
    assert echoes == [("xchain_7290004131074.json", 1_700_000_000.0)]


def test_shadow_prices_without_document_keep_not_collected(seam):
    client = seam(FakeAdapter("shadow", prices_doc=None))
    with pytest.raises(Exception, match="Not collected yet"):
        client.cross_chain(7290004131074)


def test_core_mode_pipeline_from_adapter(seam):
    doc = {"status": "healthy", "chainStatuses": []}
    assert seam(FakeAdapter("core", pipeline_doc=doc)).pipeline() is doc
    with pytest.raises(Exception, match="Read-only"):
        seam(FakeAdapter("shadow", pipeline_doc=None)).pipeline()
