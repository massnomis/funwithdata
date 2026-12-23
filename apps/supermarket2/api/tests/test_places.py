import pandas as pd
from app.logic import places


def square(w, s, e, n):
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


STORES = pd.DataFrame(
    [
        {"store_id": "a", "area_id": "r1", "is_live": True},
        {"store_id": "b", "area_id": "r1", "is_live": True},
        {"store_id": "c", "area_id": "r2", "is_live": True},
        {"store_id": "d", "area_id": float("nan"), "is_live": True},
    ]
)
AREAS = [
    {
        "properties": {"area_id": "r1", "name_he": "חיפה", "name_en": "Haifa"},
        "geometry": square(34.9, 32.7, 35.1, 32.9),
    },
    {
        "properties": {"area_id": "r2", "name_he": "עכו", "name_en": "Akko"},
        "geometry": square(35.0, 32.9, 35.1, 33.0),
    },
]
HOODS = [
    {
        "properties": {"id": 7, "name": "הדר", "settlement": "חיפה"},
        "geometry": square(34.99, 32.80, 35.01, 32.82),
    },
    {
        "properties": {"id": 8, "name": "ריקה", "settlement": "עכו"},
        "geometry": square(35.02, 32.92, 35.03, 32.93),
    },
]


def test_places_lists_towns_and_neighbourhoods_with_counts_and_bounds():
    out = places.build_places(STORES, AREAS, HOODS, {"a": 7})
    towns = {p["area_id"]: p for p in out if p["kind"] == "town"}
    assert towns["r1"]["stores"] == 2 and towns["r1"]["name"] == "Haifa"
    assert towns["r1"]["bbox"] == [34.9, 32.7, 35.1, 32.9]
    hoods = {p["hood"]: p for p in out if p["kind"] == "hood"}
    assert (
        hoods[7]["stores"] == 1 and hoods[7]["area_id"] == "r1" and hoods[7]["town_en"] == "Haifa"
    )
    assert hoods[8]["stores"] == 0 and hoods[8]["area_id"] is None


def test_town_names_match_across_dash_styles():
    areas = [
        {
            "properties": {
                "area_id": "r9",
                "name_he": "תל\u05beאביב\u2013יפו",
                "name_en": "Tel-Aviv",
            },
            "geometry": square(34.7, 32.0, 34.8, 32.1),
        }
    ]
    hoods = [
        {
            "properties": {"id": 1, "name": "לב", "settlement": "תל אביב-יפו"},
            "geometry": square(34.7, 32.0, 34.71, 32.01),
        }
    ]
    assert places.build_places(STORES, areas, hoods, {})[-1]["town_en"] == "Tel-Aviv"


def test_filter_by_town_and_neighbourhood():
    rows = pd.DataFrame({"store_id": ["a", "b", "c", "d"]})

    def ids(**kw):
        return list(places.filter_by_place(rows, STORES, hood_of={"a": 7}, **kw)["store_id"])

    assert ids(area=None, hood=None) == ["a", "b", "c", "d"]
    assert ids(area="r1", hood=None) == ["a", "b"]
    assert ids(area=None, hood=7) == ["a"]
    assert ids(area="r2", hood=7) == []


def test_places_endpoint(client, fake):
    put, data = fake
    put(data, "stores_df", lambda: STORES)
    r = client.get("/api/places")
    assert r.status_code == 200
    assert isinstance(r.json()["places"], list)


def test_deals_endpoint_filters_by_town(client, fake, monkeypatch):
    from app.routers import deals

    put, data = fake
    stores = STORES.assign(lat=32.8, lon=35.0, dot_lat=None, dot_lon=None)
    put(data, "stores_df", lambda: stores)
    monkeypatch.setattr(
        deals,
        "bargains",
        lambda _m: pd.DataFrame({"store_id": ["a", "c"], "kind": "product", "off": [30, 40]}),
    )
    monkeypatch.setattr(deals.C, "banner_deals", lambda _m: pd.DataFrame(), raising=False)
    monkeypatch.setattr(deals.C, "promo_deals", lambda: pd.DataFrame(), raising=False)
    body = client.get("/api/deals?area=r2").json()
    assert body["count"] == 1 and body["deals"][0]["store_id"] == "c"
    assert client.get("/api/deals").json()["count"] == 2
