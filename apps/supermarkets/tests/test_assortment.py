"""The stores-by-items matrix and chain / store profiles, on a made-up market."""

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import assortment as A  # noqa: E402

# Three banners with clear characters, plus a one-store banner.
#   Cheap: 10 stores, 10% under, sells everything but alcohol, dairy 20% under.
#   Mid:   10 stores, at typical, sells everything.
#   Posh:   4 stores, 15% over, sells only alcohol and snacks, plus the fruit.
#   Solo:   1 store.
AISLES = {"dairy": 12, "snacks": 12, "alcohol": 8}
BANNERS = {
    "Cheap": ("CheapCo", 10, 0.90),
    "Mid": ("MidCo", 10, 1.00),
    "Posh": ("PoshCo", 4, 1.15),
    "Solo": ("SoloCo", 1, 1.00),
}


def _market():
    rng = np.random.default_rng(7)
    products, sp, chains, stores = [], [], [], []
    bc = 7290000000000
    for cat, n in AISLES.items():
        for i in range(n):
            bc += 1
            products.append(
                {
                    "barcode": bc,
                    "name": f"מוצר {cat} {i}",
                    "category": cat,
                    "term": "חלב",
                    "typical": 10.0 + i,
                }
            )
    for banner, (brand, n_stores, mult) in BANNERS.items():
        cid = f"c-{banner}"
        chains.append(
            {
                "chain_id": cid,
                "banner": banner,
                "brand": brand,
                "is_live": True,
                "per_store": 1000.0,
            }
        )
        for k in range(n_stores):
            sid = f"{banner}-{k}"
            stores.append(
                {
                    "store_id": sid,
                    "banner": banner,
                    "brand": brand,
                    "city": f"עיר {k % 3}",
                    "city_en": f"Town {k % 3}",
                    "store_name": f"{banner} {k}",
                }
            )
            for p in products:
                cat = p["category"]
                if banner == "Cheap" and cat == "alcohol":
                    continue
                if banner == "Posh" and cat == "dairy":
                    continue
                m = mult * (0.8 / 0.9 if banner == "Cheap" and cat == "dairy" else 1)
                # Store 0 of each banner is 6% dearer than its siblings.
                m *= 1.06 if k == 0 else 1.0
                sp.append(
                    {
                        "barcode": p["barcode"],
                        "store_id": sid,
                        "chain_id": cid,
                        "price": p["typical"] * m * (1 + rng.normal(0, 0.005)),
                    }
                )
    produce = []
    for banner, (_brand, n_stores, mult) in BANNERS.items():
        for k in range(n_stores):
            for key in ("orange", "banana"):
                produce.append(
                    {
                        "key": key,
                        "store_id": f"{banner}-{k}",
                        "chain_id": f"c-{banner}",
                        "price": 8.0 * mult,
                    }
                )
    return dict(
        products=pd.DataFrame(products),
        term_en={"חלב": "Milk"},
        store_prices=pd.DataFrame(sp),
        banner_summary=pd.DataFrame(),
        produce_std=pd.DataFrame(produce),
        stores=pd.DataFrame(stores),
        chains=pd.DataFrame(chains),
    )


def _built():
    return A.build(A.assemble(**_market()))


def test_matrix_covers_who_sells_what():
    a = _built()
    m = a.matrix.set_index(["banner", "category"]).sort_index()
    assert not a.matrix.query("banner == 'Cheap' and category == 'alcohol'").shape[0]
    assert m.loc[("Mid", "alcohol"), "sells"].all()
    assert a.inputs.items["item_id"].nunique() == sum(AISLES.values()) + 2
    aisles = a.aisles.set_index(["banner", "category"])
    assert aisles.loc[("Cheap", "alcohol"), "share"] == 0
    assert aisles.loc[("Posh", "alcohol"), "share"] == 1
    assert aisles.loc[("Mid", "fruit"), "share"] == 1


def test_banner_tiers_and_range():
    b = _built().banners.set_index("banner")
    assert b.at["Cheap", "tier"] == "Discount"
    assert b.at["Posh", "tier"] == "Premium"
    assert b.at["Mid", "tier"] == "Mid-priced"
    assert b.at["Mid", "range"] == "Full range"
    assert b.at["Posh", "breadth"] < b.at["Mid", "breadth"]
    assert not b.at["Solo", "ranked"]
    assert "alcohol" in b.at["Posh", "strong"]
    assert "dairy" in b.at["Posh", "thin"]
    assert "dairy" in b.at["Cheap", "cheap_aisles"]
    assert "Discount" in b.at["Cheap", "summary"]
    assert "dairy" in b.at["Cheap", "summary"]


def test_store_profiles_compare_with_their_banner():
    s = _built().stores.set_index("store_id")
    assert len(s) == sum(v[1] for v in BANNERS.values())
    assert s.at["Mid-0", "vs_banner"] > A.STORE_PRICE_GAP
    assert "dearer than most Mid stores" in s.at["Mid-0", "summary"]
    assert abs(s.at["Mid-3", "vs_banner"]) < 1


def test_differences_name_the_extremes():
    a = _built()
    text = " ".join(A.differences(a.banners, a.aisles, a.stores))
    assert "Cheapest overall: Cheap" in text
    assert "Dearest overall: Posh" in text
    assert "Widest range: Mid" in text
    report = A.report(a)
    assert "How the chains differ" in report and "Posh" in report


def test_banner_summary_fallback_without_store_prices():
    mk = _market()
    sp = mk["store_prices"]
    summary = (
        sp.assign(banner=sp["chain_id"].str[2:])
        .groupby(["banner", "barcode"])
        .agg(stores=("store_id", "nunique"), median=("price", "median"))
        .reset_index()
    )
    summary["brand"] = summary["banner"].map({k: v[0] for k, v in BANNERS.items()})
    mk["store_prices"] = pd.DataFrame()
    mk["banner_summary"] = summary
    a = A.build(A.assemble(**mk), has_store_prices=False)
    b = a.banners.set_index("banner")
    assert b.at["Cheap", "tier"] == "Discount"
    # Store profiles still come from the produce prices.
    assert set(a.stores["banner"]) == set(BANNERS)


def test_empty_inputs():
    a = A.build(
        A.assemble(
            products=pd.DataFrame(),
            term_en={},
            store_prices=pd.DataFrame(),
            banner_summary=pd.DataFrame(),
            produce_std=pd.DataFrame(),
            stores=pd.DataFrame(columns=["store_id"]),
            chains=pd.DataFrame(columns=["chain_id", "banner", "brand", "is_live"]),
        )
    )
    assert a.empty
    assert A.differences(a.banners, a.aisles, a.stores) == []


def test_page_renders():
    from streamlit.testing.v1 import AppTest

    script = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "import assortment, test_assortment as T\n"
        "assortment.load = T._built\n"
        "from views import assortment as page\npage.render()"
    )
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception
    assert any("Cheapest overall" in m.value for m in at.markdown)
    at.selectbox(key="as_aisle").select("alcohol").run()
    assert not at.exception
    at.selectbox(key="as_store_banner").select("Posh").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == BANNERS["Posh"][1]


def test_failure_names_the_source_that_failed(monkeypatch):
    import catalog as C
    import produce as P
    from views import assortment as page

    monkeypatch.setattr(C, "STATUS", types.SimpleNamespace(state="idle"))
    monkeypatch.setattr(P, "STATUS", types.SimpleNamespace(state="error"))
    assert page._failure_where() == "fruit and vegetable prices"

    monkeypatch.setattr(C, "STATUS", types.SimpleNamespace(state="error"))
    assert page._failure_where() == "the product catalogue and fruit and vegetable prices"

    monkeypatch.setattr(P, "STATUS", types.SimpleNamespace(state="idle"))
    assert page._failure_where() == "the product catalogue"

    monkeypatch.setattr(C, "STATUS", types.SimpleNamespace(state="idle"))
    assert page._failure_where() is None


# ---------------------------------------------------------------------------
#  Fixes from the first run on real data (12 Dec 2026)
# ---------------------------------------------------------------------------


def test_level_does_not_snap_to_zero():
    # Most items cost the same everywhere; a median would read 0.
    vs = [0.0] * 6 + [-10.0] * 4
    assert float(np.median(vs)) == 0.0
    assert A._level(vs) < -3


def test_different_product_is_left_out_of_prices():
    # A cabbage salad for a cabbage (+347%), ready-cut cauliflower (+126%).
    out = A._comparable(pd.Series([346.9, 126.0, 29.6, 0.0, -70.0]))
    assert out.isna().tolist() == [True, True, False, False, True]


def test_signed_never_shows_minus_zero():
    assert A.signed(-0.3) == "0%"
    assert A.signed(4.6) == "+5%"
    assert A.signed(-7.2) == "-7%"
    assert A.signed(float("nan")) == "–"


def _banner_rows(rows):
    df = pd.DataFrame(rows, columns=["banner", "stores", "level", "breadth"])
    df["ranked"] = df["stores"] >= A.MIN_PROFILE_STORES
    df["tier"] = df["level"].map(A.tier)
    df["strong"] = [[] for _ in range(len(df))]
    return df


def test_cheaper_small_banners_are_named():
    b = _banner_rows(
        [
            ("Big cheap", 50, -10.0, 0.6),
            ("Big mid", 50, 0.0, 0.6),
            ("Big dear", 50, 12.0, 0.4),
            ("Big posh", 50, 18.0, 0.3),
            ("Tiny outlet", 2, -23.0, 0.3),
        ]
    )
    text = " ".join(A.differences(b, pd.DataFrame(), pd.DataFrame()))
    assert "Tiny outlet (23% under typical) is cheaper still" in text
    assert "Cheapest overall: Big cheap" in text


def test_store_at_banner_prices_reads_in_line():
    a = _built()
    s = a.stores.set_index("store_id")
    # Posh stores price at Posh's own level, so they sit in line with the banner.
    assert abs(s.at["Posh-2", "vs_banner"]) < 1
    assert "in line with its banner" in s.at["Posh-2", "summary"]


def test_chart_labels_skip_overlaps():
    from views import assortment as page

    b = pd.DataFrame(
        {
            "banner": ["Shufersal · Deal", "Tiv Taam", "Far away"],
            "stores": [100, 50, 10],
            "breadth_pct": [50.0, 50.5, 20.0],
            "level": [0.0, 0.2, 8.0],
        }
    )
    kept = page._label_rows(b, lim=10.0)["banner"].tolist()
    assert kept == ["Shufersal · Deal", "Far away"]


def test_chart_labels_fit_a_phone():
    from views import assortment as page

    # 8 points apart on a 20-to-60% axis: room on a wide chart, not on a phone.
    b = pd.DataFrame(
        {
            "banner": ["King Store", "Shufersal · Deal"],
            "stores": [40, 300],
            "breadth_pct": [28.0, 20.0],
            "level": [1.0, 0.5],
        }
    )
    b = pd.concat(
        [
            b,
            pd.DataFrame(
                {"banner": ["Edge"], "stores": [5], "breadth_pct": [60.0], "level": [9.0]}
            ),
        ]
    )
    b = b.reset_index(drop=True)
    assert page._label_rows(b, lim=10.0, width=1200)["banner"].tolist() == [
        "Shufersal · Deal",
        "King Store",
        "Edge",
    ]
    assert "King Store" not in page._label_rows(b, lim=10.0)["banner"].tolist()
