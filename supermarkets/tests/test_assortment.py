"""The stores-by-items matrix and chain / store profiles, on a made-up market."""

import sys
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
