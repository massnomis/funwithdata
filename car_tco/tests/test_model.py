import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import (  # noqa: E402
    DEFAULT_VEHICLES,
    ELECTRIC,
    PETROL,
    YEARS,
    Assumptions,
    Vehicle,
    blended_electricity_price,
    simulate,
    summarize,
)


def test_blended_price_weights_home_and_public():
    assert blended_electricity_price(95, 0.6, 2.5) == pytest.approx(0.95 * 0.6 + 0.05 * 2.5)
    assert blended_electricity_price(100, 0.6, 2.5) == pytest.approx(0.6)
    assert blended_electricity_price(0, 0.6, 2.5) == pytest.approx(2.5)


def test_petrol_energy_is_distance_over_km_per_litre_times_price():
    a = Assumptions(annual_km=35_000, fuel_price={y: 7.85 for y in YEARS})
    petrol = Vehicle("P", PETROL, "x", 100_000, 20)
    row = simulate([petrol], a).query("year == 1").iloc[0]
    assert row["energy"] == pytest.approx(35_000 / 20 * 7.85)
    assert row["travel_tax"] == 0
    assert row["charger"] == 0
    assert row["salary_increase"] == 0


def test_rent_is_monthly_share_of_price():
    a = Assumptions(rent_pct_petrol=0.024)
    row = simulate([Vehicle("P", PETROL, "x", 100_000, 20)], a).query("year == 1").iloc[0]
    assert row["rent"] == pytest.approx(100_000 * 0.024 * 12)


def test_electric_only_costs_and_savings():
    a = Assumptions(
        annual_km=20_000,
        electricity_price={y: 1.0 for y in YEARS},
        travel_tax_years={1: False, 2: False, 3: True, 4: True, 5: True},
        charger_cost=8_000,
        monthly_salary_increase=300,
        monthly_benefit=1_000,
        marginal_tax=0.5,
        travel_tax_per_km=0.15,
    )
    ev = Vehicle("E", ELECTRIC, "x", 150_000, 5)
    rows = simulate([ev], a).set_index("year")

    assert rows.loc[1, "charger"] == 8_000
    assert rows.loc[2, "charger"] == 0
    assert rows.loc[1, "travel_tax"] == 0
    assert rows.loc[3, "travel_tax"] == pytest.approx(20_000 * 0.15)
    assert rows.loc[1, "tax_saving"] == pytest.approx(1_000 * 0.5 * 12)
    assert rows.loc[1, "salary_increase"] == pytest.approx(300 * 12)

    expected_total_year2 = 150_000 * 0.026 * 12 + 20_000 / 5 * 1.0 - 1_000 * 0.5 * 12 + 300 * 12
    assert rows.loc[2, "total"] == pytest.approx(expected_total_year2)


def test_salary_input_is_used():
    base = Assumptions(monthly_salary_increase=0)
    raised = Assumptions(monthly_salary_increase=1_000)
    ev = [Vehicle("E", ELECTRIC, "x", 150_000, 5)]
    diff = simulate(ev, raised)["total"].sum() - simulate(ev, base)["total"].sum()
    assert diff == pytest.approx(1_000 * 12 * len(YEARS))


def test_summary_is_sorted_cheapest_first():
    yearly = simulate(DEFAULT_VEHICLES, Assumptions())
    totals = summarize(yearly)
    assert list(totals["total"]) == sorted(totals["total"])
    assert len(totals) == len(DEFAULT_VEHICLES)
    assert all(math.isfinite(x) for x in totals["total"])
