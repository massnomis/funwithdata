"""Five-year total cost of ownership (TCO): a petrol car against an electric car.

Pure calculation with no Streamlit, so it can be tested on its own. Money is in
NIS (₪).

Units
-----
* ``km_per_unit`` is kilometres per litre (petrol) or kilometres per kWh (electric).
  Energy cost per year is therefore ``annual_km / km_per_unit * price_per_unit``.
* Rent is a *monthly* share of the car's price: 0.024 means 2.4 % a month.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

YEARS = (1, 2, 3, 4, 5)
PETROL = "petrol"
ELECTRIC = "electric"

COLUMNS = [
    "model",
    "fuel",
    "year",
    "unit_price",
    "rent",
    "energy",
    "travel_tax",
    "charger",
    "tax_saving",
    "salary_increase",
    "total",
]


@dataclass(frozen=True)
class Vehicle:
    model: str
    fuel: str  # PETROL or ELECTRIC
    trim: str
    price: float
    km_per_unit: float


def _flat(value: float) -> dict[int, float]:
    return {year: value for year in YEARS}


@dataclass
class Assumptions:
    """Every input the model needs. The defaults match the original spreadsheet."""

    annual_km: float = 35_000
    rent_pct_petrol: float = 0.024  # monthly share of the car's price
    rent_pct_electric: float = 0.026
    travel_tax_per_km: float = 0.15  # ₪ per km, electric cars, in the years it applies
    fuel_price: dict[int, float] = field(default_factory=lambda: _flat(7.85))  # ₪/litre
    electricity_price: dict[int, float] = field(default_factory=lambda: _flat(1.0))  # ₪/kWh
    travel_tax_years: dict[int, bool] = field(
        default_factory=lambda: {year: year >= 3 for year in YEARS}
    )
    charger_cost: float = 7_801.11  # home charger, paid in year 1 (electric only)
    monthly_salary_increase: float = 367.5  # gross raise that comes with the electric car
    monthly_benefit: float = 1_380.0  # benefit-in-kind (שווי שימוש); its tax saving is deducted
    marginal_tax: float = 0.47


DEFAULT_VEHICLES = [
    Vehicle("Toyota Corolla Cross", PETROL, "אלם", 179_990, 20),
    Vehicle("Skoda Octavia", PETROL, "סאל", 159_990, 20),
    Vehicle("Kia EV5", ELECTRIC, "סאל", 199_000, 5.8),
    Vehicle("Tesla Model 3 LR", ELECTRIC, "אלם", 226_206, 7),
    Vehicle("Tesla Model 3", ELECTRIC, "סאל", 191_500, 7),
    Vehicle("Skoda Elroq", ELECTRIC, "סאל", 182_990, 6),
]


def blended_electricity_price(
    home_share_pct: float, home_price: float, public_price: float
) -> float:
    """Price per kWh when ``home_share_pct`` % of charging happens at home."""
    home = home_share_pct / 100
    return home * home_price + (1 - home) * public_price


def simulate(vehicles: list[Vehicle], a: Assumptions) -> pd.DataFrame:
    """One row per vehicle per year, with every cost component in its own column."""
    rows: list[dict] = []
    for v in vehicles:
        electric = v.fuel == ELECTRIC
        rent = v.price * (a.rent_pct_electric if electric else a.rent_pct_petrol) * 12
        for year in YEARS:
            unit_price = a.electricity_price[year] if electric else a.fuel_price[year]
            energy = a.annual_km / v.km_per_unit * unit_price
            travel_tax = (
                a.annual_km * a.travel_tax_per_km if electric and a.travel_tax_years[year] else 0.0
            )
            charger = a.charger_cost if electric and year == 1 else 0.0
            tax_saving = a.monthly_benefit * a.marginal_tax * 12 if electric else 0.0
            salary = a.monthly_salary_increase * 12 if electric else 0.0
            total = rent + energy + travel_tax + charger - tax_saving + salary
            rows.append(
                {
                    "model": v.model,
                    "fuel": v.fuel,
                    "year": year,
                    "unit_price": unit_price,
                    "rent": rent,
                    "energy": energy,
                    "travel_tax": travel_tax,
                    "charger": charger,
                    "tax_saving": tax_saving,
                    "salary_increase": salary,
                    "total": total,
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(yearly: pd.DataFrame) -> pd.DataFrame:
    """Five-year total per model, cheapest first."""
    return (
        yearly.groupby(["model", "fuel"], as_index=False)["total"]
        .sum()
        .sort_values("total", ignore_index=True)
    )
