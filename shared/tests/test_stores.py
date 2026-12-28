"""The stores adapter: file by default, shadow compares, core validates.

Core answers are faked at the client seam (get() returning payload dicts);
no network, no token. The shapes mirror the B4 core routes (PR #7):
{data, <legacy key>, count, total, truncated, meta}.
"""

from __future__ import annotations

import copy

import pytest

from shared import stores as S

META = {"status": "fresh", "reason": None,
        "source_time": "2026-12-28T04:00:00+00:00",
        "fetched_at": "2026-12-28T08:00:00+00:00"}


def chain(cid, code=7290001, sub=1, listings=9000, feed="2026-12-28T06:00:00+00:00"):
    return {
        "chain_id": cid,
        "chain_code": code,
        "sub_chain_code": sub,
        "name_he": f"רשת {cid}",
        "sub_name_he": "",
        "store_count": 2,
        "listings": listings,
        "observed_at": "2026-12-20T00:00:00+00:00",
        "feed_at": feed,
        "promo_rows": 120,
    }


def store(sid, cid, city="חיפה", name=None):
    return {
        "store_id": sid,
        "chain_id": cid,
        "store_number": 7,
        "name": name or f"סניף {sid}",
        "address": "הרצל 1",
        "city": city,
        "postal_code": "33000",
        "location_precision": "city",
        "last_seen": "2026-12-28T06:00:00+00:00",
        "lat": None,
        "lon": None,
        "area_id": None,
    }


def payload(key, rows, **over):
    body = {
        "data": rows,
        key: rows,
        "count": len(rows),
        "total": len(rows),
        "truncated": False,
        "meta": dict(META),
    }
    body.update(over)
    return body


# 30 chains x 20 stores: above the no-file floors (20 chains, 500 stores).
CHAINS = [chain(f"c{i}") for i in range(30)]
STORES = [store(f"s{i}-{j}", f"c{i}") for i in range(30) for j in range(20)]
PRICE_ROWS = [
    {
        "store_id": f"s{i}-0",
        "chain_id": f"c{i}",
        "store_name": f"סניף s{i}-0",
        "store_number": 7,
        "city": "חיפה",
        "price": 5.0 + i / 10,
        "unit_price": 5.0,
        "last_changed": "2026-12-27T00:00:00+00:00",
    }
    for i in range(30)
]
BC = 7290004131074


def prices_payload(rows=PRICE_ROWS, **over):
    body = payload("prices", rows, **over)
    # Actual core shape: data mirrors the rows, product named top-level.
    body.update(barcode=BC, name="חלב", manufacturer="תנובה")
    return body


def file_doc(chains=CHAINS, stores=STORES):
    """The chains.json document the Explorer would have saved."""
    by_chain = {}
    for s in stores:
        by_chain.setdefault(s["chain_id"], []).append(
            {
                "id": s["store_id"],
                "storeNumber": s["store_number"],
                "storeName": s["name"],
                "address": {
                    "storeAddress": s["address"],
                    "city": s["city"],
                    "postalCode": s["postal_code"],
                    "locationPrecision": s["location_precision"],
                },
                "lastObservedAt": s["last_seen"],
            }
        )
    return [
        {
            "chain": {
                "id": c["chain_id"],
                "chainCode": c["chain_code"],
                "subChainCode": c["sub_chain_code"],
                "chainName": c["name_he"],
                "subChainName": c["sub_name_he"],
                "storeCount": c["store_count"],
                "observedAt": c["observed_at"],
            },
            "statistics": {"storeCount": 20, "currentProductListings": c["listings"]},
            "stores": by_chain.get(c["chain_id"], []),
        }
        for c in chains
    ]


FILE = file_doc()
FILE_PRICES = {
    "productName": "חלב",
    "manufacturer": "תנובה",
    "chainComparison": [
        {
            "chainId": r["chain_id"],
            "storePrices": [
                {
                    "storeId": r["store_id"],
                    "storeName": r["store_name"],
                    "storeNumber": 7,
                    "city": r["city"],
                    "totalPrice": r["price"],
                    "unitPrice": r["unit_price"],
                    "lastUpdated": r["last_changed"],
                }
            ],
        }
        for r in PRICE_ROWS
    ],
}


class FakeClient:
    def __init__(self, answers=None, error=None):
        self.answers = answers or {
            "/v1/supermarkets/chains": payload("chains", CHAINS),
            "/v1/supermarkets/stores": payload("stores", STORES),
            "/v1/supermarkets/prices": prices_payload(),
        }
        self.error = error
        self.calls = []

    def get(self, path, params=None, stale_after_s=None):
        self.calls.append((path, params))
        if self.error:
            raise self.error
        return copy.deepcopy(self.answers[path])


def adapter(client, mode="core", clock=None):
    return S.StoresAdapter(
        client,
        environ={"ZIONDATA_STORES_SOURCE": mode},
        clock=clock or (lambda: 1000.0),
    )


def test_file_mode_never_calls_core():
    client = FakeClient(error=AssertionError("core must not be called"))
    doc, source = adapter(client, "file").chains(lambda: FILE)
    assert doc is FILE and source == "file" and client.calls == []
    doc, source = adapter(client, "banana").prices(BC, lambda: FILE_PRICES)
    assert doc is FILE_PRICES and source == "file"


def test_core_directory_builds_file_shape():
    doc, source = adapter(FakeClient()).chains(lambda: FILE)
    assert source == "core" and len(doc) == 30
    entry = doc[0]
    assert entry["chain"]["id"] == "c0"
    assert entry["chain"]["chainCode"] == 7290001
    # feed time, not the week-old directory observation
    assert entry["chain"]["observedAt"] == "2026-12-28T06:00:00+00:00"
    assert entry["chain"]["observedAtRaw"] == "2026-12-20T00:00:00+00:00"
    assert entry["statistics"]["currentProductListings"] == 9000
    assert len(entry["stores"]) == 20
    assert entry["stores"][0]["address"]["city"] == "חיפה"


def test_core_prices_build_file_shape():
    a = adapter(FakeClient())
    doc, source = a.prices(BC, lambda: FILE_PRICES)
    assert source == "core"
    assert doc["productName"] == "חלב"
    rows = [sp for ch in doc["chainComparison"] for sp in ch["storePrices"]]
    assert len(rows) == 30 and rows[0]["totalPrice"] == 5.0
    # Dated by the collector fetch (source_time), not response time.
    from datetime import datetime, timezone
    assert a.fetched_at(("prices", BC)) == datetime(
        2026, 12, 28, 4, tzinfo=timezone.utc).timestamp()


def test_core_asks_unfiltered_to_mirror_files():
    client = FakeClient()
    a = adapter(client)
    a.chains(lambda: FILE)
    a.prices(BC, lambda: FILE_PRICES)
    params = dict(client.calls)
    assert params["/v1/supermarkets/chains"]["real_only"] == "false"
    assert params["/v1/supermarkets/stores"]["live_only"] == "false"
    assert params["/v1/supermarkets/stores"]["real_only"] == "false"
    assert params["/v1/supermarkets/prices"]["live_only"] == "false"
    assert params["/v1/supermarkets/prices"]["include_outliers"] == "true"


def test_shadow_serves_file_and_compares_once_per_ttl():
    client = FakeClient()
    a = adapter(client, "shadow")
    doc, source = a.chains(lambda: FILE)
    assert doc is FILE and source == "shadow-file"
    a.chains(lambda: FILE)
    assert len(client.calls) == 2  # chains + stores, once
    doc, source = a.prices(BC, lambda: FILE_PRICES)
    assert doc is FILE_PRICES and source == "shadow-file"
    assert len(client.calls) == 3


def test_shadow_core_failure_still_serves_file():
    a = adapter(FakeClient(error=RuntimeError("core down")), "shadow")
    assert a.chains(lambda: FILE) == (FILE, "shadow-file")


def test_core_failure_falls_back_to_file_then_last_good():
    now = [1000.0]
    client = FakeClient()
    a = adapter(client, "core", clock=lambda: now[0])
    assert a.chains(lambda: FILE)[1] == "core"
    client.error = RuntimeError("core down")
    now[0] += 7200  # past the TTL: refetch fails, last good serves
    doc, source = a.chains(lambda: FILE)
    assert source == "last-good" and len(doc) == 30
    # A fresh adapter with core down serves the file, then throttles.
    b = adapter(client, "core", clock=lambda: now[0])
    assert b.chains(lambda: FILE) == (FILE, "file")
    calls = len(client.calls)
    assert b.chains(lambda: FILE) == (FILE, "file")
    assert len(client.calls) == calls  # retry throttle: no second wait on core


def test_core_without_file_or_core_is_none():
    a = adapter(FakeClient(error=RuntimeError("down")), "core")
    assert a.chains(lambda: None) == (None, "none")
    assert a.prices(BC, lambda: None) == (None, "none")


@pytest.mark.parametrize(
    "answers",
    [
        {"/v1/supermarkets/chains": payload("chains", CHAINS, truncated=True)},
        {"/v1/supermarkets/chains": payload("chains", CHAINS, count=3, total=30)},
        {
            "/v1/supermarkets/chains": payload(
                "chains", CHAINS, meta={"status": "partial", "reason": "half"}
            )
        },
        {"/v1/supermarkets/chains": payload(
            "chains", CHAINS, meta={"status": "stale", "reason": "import stalled"})},
        {"/v1/supermarkets/chains": payload("chains", CHAINS[:10])},  # <70% of file
        {"/v1/supermarkets/stores": payload("stores", STORES[:100])},
        {"/v1/supermarkets/stores": payload("stores", STORES + [store("sx", "nope")])},
        {"/v1/supermarkets/stores": payload("stores", STORES + [STORES[0]])},
    ],
)
def test_unusable_directory_rejected_for_file(answers):
    client = FakeClient()
    client.answers.update(answers)
    doc, source = adapter(client).chains(lambda: FILE)
    assert doc is FILE and source == "file"


def test_small_directory_without_file_rejected():
    client = FakeClient(
        {
            "/v1/supermarkets/chains": payload("chains", CHAINS[:5]),
            "/v1/supermarkets/stores": payload("stores", STORES[:50]),
        }
    )
    assert adapter(client).chains(lambda: None) == (None, "none")


@pytest.mark.parametrize(
    "rows",
    [
        PRICE_ROWS[:5],  # under half the file's rows
        [{**PRICE_ROWS[0], "price": 0}, *PRICE_ROWS[1:]],
        [*PRICE_ROWS, PRICE_ROWS[0]],  # duplicate store
    ],
)
def test_unusable_prices_rejected_for_file(rows):
    client = FakeClient({"/v1/supermarkets/prices": prices_payload(rows)})
    doc, source = adapter(client).prices(BC, lambda: FILE_PRICES)
    assert doc is FILE_PRICES and source == "file"


def test_prices_for_wrong_barcode_rejected():
    body = prices_payload()
    body["barcode"] = 123
    client = FakeClient({"/v1/supermarkets/prices": body})
    assert adapter(client).prices(BC, lambda: FILE_PRICES)[1] == "file"


def test_compare_directory_reports_diffs():
    stores = [dict(s) for s in STORES]
    stores[0]["city"] = "עכו"
    summary = S.compare_directory(
        FILE, payload("chains", CHAINS[:-1]), payload("stores", stores[:-20])
    )
    assert summary["chains_missing_from_core"] == ["c29"]
    assert summary["file_stores"] == 600 and summary["core_stores"] == 580
    assert summary["store_diffs"]["city"]["count"] == 1


def test_compare_prices_reports_diffs():
    rows = [dict(r) for r in PRICE_ROWS]
    rows[0]["price"] += 1.0
    summary = S.compare_prices(BC, FILE_PRICES, prices_payload(rows[:-1]))
    assert summary["price_diffs"] == 1
    assert summary["stores_missing_from_core"] == ["s29-0"]
    assert summary["max_delta"] == 1.0


def test_pipeline_only_in_core_after_directory():
    a = adapter(FakeClient(), "core")
    assert a.pipeline() is None
    a.chains(lambda: FILE)
    doc = a.pipeline()
    assert doc["chainStatuses"][0]["lastUpdate"] == "2026-12-28T06:00:00+00:00"
    assert doc["chainStatuses"][0]["PromoListingCount"] == 120
    assert adapter(FakeClient(), "shadow").pipeline() is None
