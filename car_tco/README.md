# Car TCO: petrol vs electric, five years

A simulator for the five-year total cost of ownership (TCO) of a petrol car
against an electric car, in NIS. The page is in Hebrew.

Costs modelled per year: lease (a monthly share of the car's price), energy
(distance ÷ km per litre or per kWh × price), the travel tax on electric cars
(in the years you switch it on), the home charger (year 1), the benefit-in-kind
tax saving and the gross salary increase that comes with an electric car.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (the model only, no UI):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Layout

```
model.py                 the calculation (pure pandas, no Streamlit)
app.py                   the Streamlit page: sidebar inputs, charts, tables
data/gas_prices.csv      petrol price history shown on the second tab
tests/test_model.py      checks on the model
```

## Changes from the first version

* The gross salary increase slider had no effect: the old script read the
  default from a constant instead of the slider. It now counts, and at the
  default value the results are unchanged.
* Vehicle list, assumptions and calculation are separate from the page, so the
  model can be tested and reused.
* The price history uses real dates on its chart. The source dates are written
  day-first (DD/MM/YYYY), so `02/06/2024` is stored as 2 June 2024.

## Open questions

* The source of the petrol price history is not cited in the original file.
  Check it before quoting it.
* The benefit-in-kind saving and the salary increase are domain assumptions
  from the original spreadsheet. They are shown as inputs, not endorsed.
