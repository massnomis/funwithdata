"""Pro analyst: pure maths (via node), honesty labels, and the yield gate.

The calculator core is plain JS with no data of its own; these tests pin
its definitions so the page cannot quietly drift, and check that the
page keeps its source/period/sample and unknown labels.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
CORE = SITE / "assets" / "analyst-core.js"
APP = (SITE / "assets" / "app.js").read_text(encoding="utf-8")
INDEX = (SITE / "index.html").read_text(encoding="utf-8")

BASE = {
    "price": 2_000_000, "equityPct": 25, "ratePct": 4.5, "termYears": 25,
    "taxFeesPct": 5, "rentMonthly": 6000, "vacancyPct": 5,
    "maintenanceMonthly": 500, "insuranceMonthly": 150, "managementPct": 5,
    "rentGrowthPct": 2, "exitYears": 10, "appreciationPct": 2,
    "sellingCostsPct": 2, "alternativeReturnPct": 4,
}


def run_core(expr):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    script = f"const A=require({json.dumps(str(CORE))});const inp={json.dumps(BASE)};console.log(JSON.stringify({expr}))"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_deal_definitions():
    d = run_core("A.deal(inp)")
    assert d["grossYieldPct"] == pytest.approx(3.6)
    # NOI: 6000*12*0.95 collected, less 5% management, less 650*12 fixed.
    assert d["noi"] == pytest.approx(6000 * 12 * 0.95 * 0.95 - 650 * 12)
    assert d["capRatePct"] == pytest.approx(d["noi"] / 2_000_000 * 100)
    assert d["initialCash"] == pytest.approx(500_000 + 100_000)
    assert d["monthlyCashFlow"] == pytest.approx(d["annualCashFlow"] / 12)
    assert d["irrPct"] is not None


def test_break_evens_zero_the_cash_flow():
    be = run_core("({rent:A.deal(inp).breakEvenRent, price:A.deal(inp).breakEvenPrice})")
    at_rent = run_core(f"A.deal({{...inp, rentMonthly:{be['rent']}}}).monthlyCashFlow")
    at_price = run_core(f"A.deal({{...inp, price:{be['price']}}}).monthlyCashFlow")
    assert at_rent == pytest.approx(0, abs=1)
    assert at_price == pytest.approx(0, abs=1)


def test_sensitivity_moves_the_right_way():
    grid = run_core("A.sensitivity(inp,[-20,0,20],[-2,0,2])")
    coc = [[c["cashOnCashPct"] for c in row["cells"]] for row in grid]
    assert coc[0][1] < coc[1][1] < coc[2][1]  # more rent, better cash-on-cash
    assert coc[1][0] > coc[1][1] > coc[1][2]  # higher rate, worse


def test_comps_stats_and_explicit_adjustments():
    s = run_core("A.compsStats([10000,12000,14000,16000,100000])")
    assert s == {"n": 5, "median": 14000, "q1": 12000, "q3": 16000, "iqr": 4000}
    assert run_core("A.adjustedPpm(10000,[2,-1,3,0,1])") == pytest.approx(10500)
    assert run_core("A.compsStats([]).n") == 0


def test_yield_colour_is_solid_green_to_red():
    assert run_core("A.yieldColor(6,2,6)") == "rgb(39,174,96)"   # high yield: green
    assert run_core("A.yieldColor(2,2,6)") == "rgb(192,57,43)"   # low yield: red
    assert run_core("A.yieldColor(null,2,6)") == "#3a3d37"        # no data: grey


def test_momentum_carries_samples_and_gate():
    rows = [[2024, 10000, 1, 40, True, 80], [2025, 11000, 1, 20, True, 80]]
    mom = run_core(f"A.momentum({json.dumps(rows)},2025)")
    one = mom[0]
    assert one["changePct"] == pytest.approx(10)
    assert (one["nThen"], one["nNow"], one["belowGate"]) == (40, 20, True)
    assert mom[1]["changePct"] is None  # no 2022 row: no invented change


def test_csv_escapes():
    assert run_core('A.toCsv([["a,b",1],["x\\"y",null]])') == '"a,b",1\r\n"x""y",\r\n'


def test_page_is_wired_and_labelled_honestly():
    assert 'href="#/analyst"' in INDEX and "analyst-core.js" in INDEX
    assert 'head === "analyst"' in APP
    for label in ["Analyse", "Compare", "Watchlist"]:
        assert label in APP
    # Every-number honesty: source, period, sample, gate, unknowns.
    for phrase in [
        "Tax Authority closed deals",
        "n ≥ 30",
        "sample size not published in the bundled file",
        "unknown — not shown yet",          # building age / GovMap pending
        "No invented listings",
        "illustrative placeholder dated Dec 2026",  # tax/fees default
        "no hidden model",
        "checked only when you open this page",     # watchlist, no alerts
        "not a forecast",
    ]:
        assert phrase in APP, phrase


def test_yield_gate_has_ranked_towns_in_bundled_data():
    towns = {str(t["code"]): t for t in json.loads((SITE / "data/towns.json").read_text())}
    rent = json.loads((SITE / "data/rent.json").read_text())["towns"]
    meta = json.loads((SITE / "data/meta.json").read_text())
    ranked = [
        c for c, r in rent.items()
        if r.get("yield") is not None and c in towns
        and towns[c]["reliable"] and towns[c]["ppm_year"] == meta["latest_full_year"]
        and towns[c]["clean_sales"] >= 30
    ]
    assert len(ranked) >= 20


def test_buy_vs_rent_does_not_double_count_rent():
    # Hand-checkable simple case: buy outright for ₪1m, no costs/tax,
    # rent ₪5,000/mo, sell after 1 year at the same price, alternative
    # return 0%. Buying saves exactly one year of rent: ahead by ₪60k,
    # NOT ₪120k (rent added to buying AND subtracted from renting).
    simple = {
        "price": 1_000_000, "equityPct": 100, "ratePct": 0, "termYears": 25,
        "taxFeesPct": 0, "rentMonthly": 5000, "vacancyPct": 0,
        "maintenanceMonthly": 0, "insuranceMonthly": 0, "managementPct": 0,
        "rentGrowthPct": 0, "exitYears": 1, "appreciationPct": 0,
        "sellingCostsPct": 0, "alternativeReturnPct": 0,
    }
    r = run_core(f"A.buyVsRent({json.dumps(simple)})")
    assert r["buyWealth"] == pytest.approx(1_000_000)
    assert r["rentWealth"] == pytest.approx(940_000)
    assert r["difference"] == pytest.approx(60_000)
    # Zero rent: neither side ahead.
    r0 = run_core(f"A.buyVsRent({{...{json.dumps(simple)}, rentMonthly:0}})")
    assert r0["difference"] == pytest.approx(0)
    # Identity: difference == FV(deal cash flows incl. -initialCash),
    # i.e. rent cancels rather than counting twice, on the full inputs.
    ident = run_core(
        "(()=>{const d=A.deal(inp);const alt=inp.alternativeReturnPct/100;"
        "const fv=d.cashflows.reduce((s,c,i)=>s+c*Math.pow(1+alt,d.years.length-i),0);"
        "return {diff:A.buyVsRent(inp).difference, fv};})()"
    )
    assert ident["diff"] == pytest.approx(ident["fv"], rel=1e-9)


def test_town_gross_yield_is_rent12_over_median():
    # Tel Aviv bundled figures: rent ₪8,000, median ₪4,100,000 -> 2.34%,
    # not the pipeline index (2.72%), which must stay labelled separate.
    assert run_core("A.townGrossYield(8000,4100000)") == pytest.approx(8000 * 12 / 4_100_000 * 100)
    assert run_core("A.townGrossYield(0,4100000)") is None
    assert run_core("A.townGrossYield(8000,0)") is None
    for phrase in [
        "average rent × 12 ÷ median sale price",
        "pipeline yield index",
        "different basis, not ranked",
        "only the gross yield is ranked",
        "rent counted once on each side",
        "Example property B (illustrative — edit or clear)",
        "Defaults are illustrative examples (Dec 2026)",
        "data-an-tab",           # inputs preserved across tabs
        "an-verdict",            # sticky verdict
        "an-sens",               # sensitivity fits phone
        "Show all",              # yield top-10 + expand
        "מונחים מרכזיים והסתייגויות",  # Hebrew key terms/caveats
        "תשואה ברוטו",
    ]:
        assert phrase in APP, phrase


def test_yield_ranking_uses_computed_definition_in_bundled_data():
    towns = {str(t["code"]): t for t in json.loads((SITE / "data/towns.json").read_text())}
    rent = json.loads((SITE / "data/rent.json").read_text())["towns"]
    meta = json.loads((SITE / "data/meta.json").read_text())
    ranked = []
    for c, r in rent.items():
        t = towns.get(c)
        if t and r.get("rent") and t.get("price") and t["reliable"] \
                and t["ppm_year"] == meta["latest_full_year"] and t["clean_sales"] >= 30:
            ranked.append((r["rent"] * 12 / t["price"] * 100, c, r.get("yield")))
    assert len(ranked) >= 20
    # The pipeline index genuinely disagrees for some ranked towns, which
    # is why ranking by it while showing rent/median was misleading.
    assert any(y is not None and abs(y - gy) > 0.3 for gy, _, y in ranked)
