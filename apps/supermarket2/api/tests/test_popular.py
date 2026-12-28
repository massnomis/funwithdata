from app.logic.popular import popular_rows, rank_search

ROWS = [
    {"barcode": 1, "name": "חלב תנובה 3%", "category": "dairy", "stores": 1800,
     "banners": 30, "typical": 7.35, "min": 6.9, "max": 8.5},
    {"barcode": 2, "name": "במבה", "category": "snacks", "stores": 1700,
     "banners": 28, "typical": 4.0, "min": 3.0, "max": 6.0},
    {"barcode": 3, "name": "חלב שוקו", "category": "dairy", "stores": 900,
     "banners": 20, "typical": 9.0, "min": 8.0, "max": 10.0},
    {"barcode": 4, "name": "נדיר", "category": "dairy", "stores": 0,
     "banners": 0, "typical": None, "min": None, "max": None},
]


def test_popular_ranked_by_stores_with_spread():
    out = popular_rows(ROWS, limit=2)
    assert [r["barcode"] for r in out] == ["1", "2"]
    assert out[0]["rank"] == 1 and out[0]["spread_pct"] == 23.2


def test_popular_category_filter():
    out = popular_rows(ROWS, category="dairy")
    assert [r["barcode"] for r in out] == ["1", "3"]


def test_search_most_stores_first_within_relevance():
    hits = [
        {"barcode": "9", "name": "ופל בטעם חלב", "feeds": 5},
        {"barcode": "1", "name": "חלב תנובה 3%", "feeds": 2},
        {"barcode": "3", "name": "חלב שוקו", "feeds": 3},
    ]
    out = rank_search(hits, ROWS, "חלב")
    assert [r["barcode"] for r in out] == ["1", "3", "9"]
    assert out[0]["stores"] == 1800 and out[0]["typical"] == 7.35
