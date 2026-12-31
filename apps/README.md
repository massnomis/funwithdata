# Ziondata apps

Each directory is a self-contained Ziondata.link application. Apps import nothing from one
another, except the two weather apps, which share `weather/weather_core.py` (the server also reads the municipal boundaries in `supermarkets/assets/`). Two of them read map shapes through `shared/` when it is there, and their own files otherwise; shared Python lint settings live in the repository-level `ruff.toml`.

| App | Stack | Build / run | Tests |
|---|---|---|---|
| `hub` | Static page + stdlib status server | `python3 apps/hub/serve.py` | `python3.11 -m pytest apps/hub/tests -q` |
| `buses` (Zion Transport) | Streamlit | `cd apps/buses && streamlit run app.py` | `cd apps/buses && python3.11 -m pytest -q` |
| `supermarkets` (Supermarket Explorer) | Streamlit | `cd apps/supermarkets && streamlit run app.py` | `cd apps/supermarkets && python3.11 -m pytest -q` |
| `nadlan_prices` (Israel Property Prices) | Streamlit | `cd apps/nadlan_prices && streamlit run app.py` | `cd apps/nadlan_prices && python3.11 -m pytest -q` |
| `nadlan2` | Static HTML/JS + JSON data | Serve `apps/nadlan2/` with any static file server | `cd apps/nadlan2 && python3.11 -m pytest -q` |
| `nadlan2_service` (optional data API for `nadlan2`) | FastAPI | see [`nadlan2/README.md`](nadlan2/README.md#service-optional) | `cd apps/nadlan2_service && python3.11 -m pytest -q` |
| `flight_radar` (Sky Radar) | Streamlit | `cd apps/flight_radar && streamlit run app.py` | `cd apps/flight_radar && python3.11 -m pytest -q` |
| `planes` (Sky over Israel) | Python server + static page | `cd apps/planes && python3 server.py` | `cd apps/planes && python3.11 -m pytest -q` |
| `mapping_aliyah` (Mapping Aliyah) | Streamlit | `cd apps/mapping_aliyah && streamlit run app.py` | `cd apps/mapping_aliyah && python3.11 -m pytest -q` |
| `bus_map_prototype` (Bus Map) — **stale copy, not live**; live bus2 is the private `massnomis/bus-map-prototype` repo, do not edit this copy for bus2 (see its README) | FastAPI + MapLibre | `cd apps/bus_map_prototype && .venv/bin/python server.py` | `cd apps/bus_map_prototype && .venv/bin/python -m unittest tests.test_server tests.test_backends` |
| `govmap` (GovMap Explorer) | Stdlib Python server + static page | `cd apps/govmap && python3 server.py` | `cd apps/govmap && python3 -m unittest discover -s tests` |
| `other_open_data` (Other open data) — **canonical**, other.ziondata.link | Streamlit | `cd apps/other_open_data && streamlit run app.py` | `cd apps/other_open_data && python3.11 -m pytest -q` |
| `weather` (Israel Weather), weather.ziondata.link | Stdlib Python server + static page | `cd apps/weather && python3 server.py` | `cd apps/weather && python3 -m unittest discover -s tests` |
| `weather_streamlit` (Israel Weather, Streamlit version) | Streamlit | `cd apps/weather_streamlit && streamlit run app.py` | `cd apps/weather_streamlit && python3.11 -m pytest -q` |
| `nachalot` (Nachalot), nachalot.ziondata.link | Stdlib Python server + static page | `cd apps/nachalot && python3 server.py` | `cd apps/nachalot && python3 -m pytest tests -q` |
| `supermarket2` (Basket Map) | FastAPI + React/Vite | `cd apps/supermarket2/web && npm ci && npm run build`; API: `cd apps/supermarket2/api && uvicorn app.main:app` | `cd apps/supermarket2/web && npm test`; `cd apps/supermarket2/api && python3.11 -m pytest -q` |

Install each app's own requirements first (for example `pip install -r requirements.txt`, or
`npm ci` in `apps/supermarket2/web`). Python apps target Python 3.11. `supermarket2` and the
`bus_map_prototype` server need the cache/data described in their own READMEs.

From the repository root, the Python tests can be run together (Basket Map's run on their own, as in
the table) with:

```bash
python3.11 -m pytest apps -q
```

Lint from the root with `ruff check .` and `ruff format --check .`.
