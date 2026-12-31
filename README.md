# funwithdata

Small data projects, one folder each, all served from **ziondata.link**.
Each project is self-contained with its own requirements and tests; stacks
vary (Streamlit, FastAPI, static pages — see `apps/README.md`). Which copy
of a topic is canonical, legacy or dormant is in [`REGISTRY.md`](REGISTRY.md).

| Project | Folder | What it does | Live at | Data source |
|---|---|---|---|---|
| Zion Transport | [`apps/buses/`](apps/buses/README.md) | Where Israel's buses are right now, every line's route and stops, and the busiest corridors | bus.ziondata.link | Open Bus Stride API (Hasadna), Ministry of Transport GTFS |
| Supermarket Explorer | [`apps/supermarkets/`](apps/supermarkets/README.md) | Grocery prices, stores and promotions from every Israeli chain | supermarkets.ziondata.link | Open Israeli Supermarkets API |
| Israel property prices | [`apps/nadlan_prices/`](apps/nadlan_prices/README.md) | Average sale price and rent by rooms for every town and neighbourhood, individual resale deals with CSV download, and medians by place and year since 1998 | nadlan.ziondata.link | nadlan.gov.il public pages, Tax Authority deal records via over.org.il, CBS |
| Live aircraft radar | [`apps/flight_radar/`](apps/flight_radar/README.md) | Aircraft near any point, with trails, routes, and military aircraft worldwide | flights.ziondata.link | adsb.lol, OpenSky |
| Sky over Israel | [`apps/planes/`](apps/planes/README.md) | The Israeli fleet overhead, who operates it, and what's inbound to Ben Gurion | planes.ziondata.link | adsb.lol, OpenSky |
| Mapping Aliyah | [`apps/mapping_aliyah/`](apps/mapping_aliyah/README.md) | When each town, kibbutz, moshav and village in Israel and the Palestinian territories was founded, with founding movement and socioeconomic cluster | mappingaliya.ziondata.link | CBS localities and socioeconomic clusters (data.gov.il), OpenStreetMap, Wikidata |
| Nadlan 2 | [`apps/nadlan2/`](apps/nadlan2/README.md) | Median sale prices per square metre for towns and neighbourhoods across Israel | nadlan2.ziondata.link | Tax Authority deal records |
| Basket Map | [`apps/supermarket2/`](apps/supermarket2/README.md) | Price a shopping basket across Israeli chains, by town and neighbourhood | supermarket2.ziondata.link | Open Israeli Supermarkets API |
| Bus Map | private `massnomis/bus-map-prototype` repo (live); stale in-repo copy pending port-then-delete | A live map of Israel's buses, on a small API with a MapLibre front end | bus2.ziondata.link | Open Bus Stride API (Hasadna) |
| Other open data | [`apps/other_open_data/`](apps/other_open_data/README.md) | Playground for live Israeli open-data resources | other.ziondata.link | Israel-Open-Data-Resources index |
| GovMap Explorer | [`apps/govmap/`](apps/govmap/README.md) | Israel's open cadastral layers: parcels, blocks, local authorities; tap a parcel for its gush, number and registered area | govmap.ziondata.link | GovMap open GeoServer (Survey of Israel), OpenStreetMap |
| Israel Weather | [`apps/weather/`](apps/weather/README.md), Streamlit version [`apps/weather_streamlit/`](apps/weather_streamlit/README.md) | Temperature map by town, forecasts, rain radar, sea and Shabbat times | weather.ziondata.link (not yet in DNS) | Open-Meteo, RainViewer, Hebcal, OpenStreetMap |
  nachalot/             Nachalot (static page + server)          nachalot.ziondata.link
| Nachalot | [`apps/nachalot/`](apps/nachalot/README.md) | Farmstead business yields, sale comps, closed deals, moshav collective shares, calculator | nachalot.ziondata.link | Public listings, Tax Authority aggregates, Ministry of Agriculture budgets |

## Canonical sites

The secondary sites are the canonical (main) versions, and the templates the iOS apps are
judged against (see [`ios/README.md`](ios/README.md)):

| Topic | Canonical site | Folder | iOS template for | Older primary site (still live) |
|---|---|---|---|---|
| Buses | bus2.ziondata.link (Bus Map) | private `massnomis/bus-map-prototype` repo (`~/bus-map-prototype` on the PC) | Bus2 | bus.ziondata.link (`apps/buses/`) |
| Supermarkets | supermarket2.ziondata.link (Basket Map) | `apps/supermarket2/` | Basket Map | supermarkets.ziondata.link (`apps/supermarkets/`) |
| Property prices | nadlan2.ziondata.link (Nadlan 2) | `apps/nadlan2/` | Nadlan | nadlan.ziondata.link (`apps/nadlan_prices/`) |

New feature and parity work goes to the canonical sites first. The older primary sites are
**not redirected and not retired**: they stay live at their current addresses, keep their data
pipelines, and carry a banner at the top linking to the canonical site. That banner is one
`st.info(...)` line in each primary app's `app.py`, right after `site_polish.apply(...)`
(search for "Canonical-site banner"); removing it is deleting that line. It is deliberately
not in `shared/site_polish.py`: that file is copied byte-identically into six Streamlit apps
(including flights and mapping aliyah, which have no canonical successor), so a banner there
would touch all six for a change only three of them want.

The full canonical/legacy/dormant table, including duplicate same-name modules and
approval state per topic, is in [`REGISTRY.md`](REGISTRY.md).

Redirecting or retiring a primary site is a separate decision that needs Samuel's explicit
approval for that site. The criteria and checklist are in [`HANDOFF.md`](HANDOFF.md),
"Canonical sites, banner and redirect plan". Until that approval, do not add DNS or
Cloudflare redirects, do not stop the primary units, and do not delete their code or data.

The front page in [`apps/hub/`](apps/hub/index.html) is what **https://ziondata.link** serves. `www.ziondata.link` redirects to the apex. [`apps/hub/serve.py`](apps/hub/serve.py) also checks each live app and reports it on the page (`/api/status`).
A site with a `data_url` in [`apps/hub/sites.json`](apps/hub/sites.json) also shows its data age or feed health:
**Data old** past the app's age limit, **Degraded** when the app reports a fault (or, with
`health_required`, its health check does not answer). `planned` is only for sites that are not deployed.

**How the live site actually runs** (systemd user units on the PC behind a Cloudflare tunnel;
see [`ops/README.md`](ops/README.md)), what is blocked, and what to do next: see
[`HANDOFF.md`](HANDOFF.md). The Docker/Caddy deployment below and the old Mac launchd setup are
stale alternatives kept as rollback — neither is live (see "Deploy" below).

**Separate projects, not one app:**

* **Live aircraft radar** (`apps/flight_radar/`) is the flight-tracking app above. It is its own project.
* **Mapping Aliyah** (`apps/mapping_aliyah/`) is a different project from the aircraft radar: a map of
  when each place was founded.

## Repository layout

```
apps/
  hub/                  front page and live status               live at ziondata.link
  buses/                Zion Transport (Streamlit app)          live at bus.ziondata.link
  supermarkets/         Supermarket Explorer (Streamlit app)     live at supermarkets.ziondata.link
  nadlan_prices/        prices, deals and history since 1998     live at nadlan.ziondata.link
  nadlan2/              static town and neighbourhood price map  live at nadlan2.ziondata.link
  flight_radar/         Sky Radar (Streamlit app)                live at flights.ziondata.link
  planes/               Sky over Israel (static page + server)   live at planes.ziondata.link
  mapping_aliyah/       founding years of every locality         live at mappingaliya.ziondata.link
  supermarket2/         Basket Map API + React front end         live at supermarket2.ziondata.link
  govmap/               GovMap Explorer (static page + server)   govmap.ziondata.link
  other_open_data/      open-data playground (Streamlit app)     live at other.ziondata.link
  weather/              Israel Weather (static page + server)    weather.ziondata.link (DNS pending)
  weather_streamlit/    Israel Weather (Streamlit app)           weather-app.ziondata.link (DNS pending)
shared/                 place names and ziondata-core adapters used by the sites
deploy/Caddyfile        stale alternative, kept as rollback: not the live setup
docker-compose.yml      stale alternative, kept as rollback: live is PC systemd (ops/README.md)
ruff.toml               shared lint and format settings
```

Every application in this repo lives under `apps/` and keeps its own dependencies and tests.
The one exception is Bus Map (bus2): its live code is the private `massnomis/bus-map-prototype`
repo, checked out at `~/bus-map-prototype` on the PC. The copy at
`apps/bus_map_prototype/` is a stale copy, not live: do not edit it for bus2; port any unported work (e.g. /api/area) to the private repo, then delete it.
`apps/nadlan2_service/` is dormant and not deployed (see its README). The hub reads
`apps/hub/sites.json`. See [`apps/README.md`](apps/README.md) for per-app build commands.

## Run one project locally

Each project runs from its own folder:

```bash
cd apps/buses               # or apps/supermarkets, apps/flight_radar, apps/nadlan_prices, apps/mapping_aliyah
pip install -r requirements.txt
streamlit run app.py
```

Tests run on your machine. This repository has no GitHub Actions.

```bash
pip install pytest pandas numpy
python -m pytest apps/hub/tests apps/planes/tests -q
cd apps/buses && python -m pytest -q
```

Other apps with a `tests/` folder: `cd` into that app and run `python -m pytest`.

Supermarket Explorer needs an API token: set `OSM_API_TOKEN` or add it to
`apps/supermarkets/.streamlit/secrets.toml` (not committed).

## Deploy to ziondata.link

The live sites run on the PC (WSL Ubuntu) as systemd user units behind a Cloudflare
tunnel — see [`ops/README.md`](ops/README.md) for units and ports, and
[`HANDOFF.md`](HANDOFF.md) for history. DNS is proxied by Cloudflare.
The Mac launchd setup described in older revisions, and the Docker/Caddy stack
below, are **stale and not live**; they are kept in the repo as rollback artefacts
only. Do not deploy from them without re-checking every hostname, port and path:
the compose/Caddy files predate bus2, supermarket2 and nadlan2 as live sites.
These names answer today:

| Name | What it serves |
|---|---|
| `ziondata.link`, `www` | [`apps/hub/`](apps/hub/index.html) (`www` redirects to the apex) |
| `bus` | Zion Transport |
| `supermarkets` | Supermarket Explorer |
| `flights` | Sky Radar |
| `planes` | Sky over Israel |
| `mappingaliya` | Mapping Aliyah |
| `nadlan` | Israel property prices |
| `bus2` | Bus Map (canonical bus site) |
| `supermarket2` | Basket Map (canonical supermarket site) |
| `nadlan2` | Nadlan 2 (canonical property site) |
| `govmap` | GovMap Explorer |
| `other` | Other open data playground |

`katzrin` and `telaviv` are not in DNS. Those apps were folded into nadlan. `buses` (plural) is not a name that exists.

Docker with Caddy is a stale alternative that has not been the live setup and does
not cover every live hostname. It is kept as a rollback sketch, not a deploy path.

1. **DNS.** At the domain's registrar, add an `A` record for each live name
   pointing at the server's public IP address: the apex, `www`, `bus`,
   `supermarkets`, `flights`, `planes`, `mappingaliya` and `nadlan`.

   Ports 80 and 443 must be open on the server.

2. **Secrets.** On the server, in the repository folder:

   ```bash
   cp .env.example .env
   # fill in OSM_API_TOKEN
   # HUB_OWNER_TOKEN is optional; see HANDOFF.md
   ```

3. **Start.**

   ```bash
   docker compose up -d --build
   docker compose ps
   docker compose logs -f caddy
   ```

4. **Update.** After pulling new commits on `main`:

   ```bash
   git pull
   docker compose up -d --build
   ```

Caddy only issues certificates for names whose DNS already points at the server,
so give the DNS records a few minutes before the first start.

## Conventions

* One folder per project. Nothing in a project imports from another project.
* Each project pins its runtime needs in its own `requirements.txt`, and keeps
  tests in `tests/`.
* Format and lint with `ruff` from the repository root:

  ```bash
  pip install ruff
  ruff format . && ruff check .
  ```

* Changes go to `main`.

## History

This repository started as this app alone (then called Stride Explorer). Its earlier stand-alone
experiments (`buspp.py`, `main_.py`, `supermarket.py`, `live.html`) were removed
in the restructure. They remain in git history, at commit `60ff885`.
