# Israel Weather (weather.ziondata.link)

**Status: canonical**

A phone-first map of Israel shaded town by town from green (coolest) to red (warmest), with
current, 24-hour and 7-day forecasts, rain radar, heat and cold lists, sea conditions, Shabbat
times, Hebrew/English and on-device location. Standard library only.

```bash
cd apps/weather && python3 server.py          # http://127.0.0.1:8832
cd apps/weather && python3 -m unittest discover -s tests
```

`weather_core.py` holds everything that talks to the outside world; the Streamlit version
(`apps/weather_streamlit/`) imports it too.

## Port

8832, not 8830: `ops/systemd/ziondata-borsa-internal.service` already binds 8830 and is a private
app. A public tunnel to 8830 could publish it. `WEATHER_PORT` overrides.

## Data

| What | Source | Cached | Served when the source fails |
|---|---|---|---|
| Town temperatures | Open-Meteo forecast | 1 h | up to 6 h, marked stale |
| Town forecast | Open-Meteo forecast | 30 min | up to 6 h, marked stale |
| Sea | Open-Meteo marine | 1 h | up to 12 h, marked stale |
| Radar | RainViewer | 5 min | up to 30 min, marked stale |
| Shabbat | Hebcal | 1 h | up to 24 h, marked stale |
| Boundaries | `apps/supermarkets/assets/areas.geojson` (OpenStreetMap, ODbL) | file | n/a |

- Attribution: "Weather data by Open-Meteo.com" (CC BY 4.0), RainViewer, Hebcal, OpenStreetMap.
- Terms to keep in mind: Open-Meteo's free tier is for non-commercial use, up to 10,000 calls a
  day, counting each location. RainViewer's free tiles stop at zoom 7 and are meant for personal
  or educational use.
- Towns within about 11 km share one forecast point to stay inside the allowance.
- HTTP 429 stops all calls to that provider for at least 15 minutes (until the next UTC day for a
  daily limit). `WEATHER_DAILY_BUDGET` caps Open-Meteo calls per process; the counter resets on
  restart.
- A missing reading is shown as "—" or grey. Nothing is estimated.
- Visitors can only request towns by id. Location is matched to a town in the browser.
- Basemap labels are hidden because Hebrew would render reversed without an extra script; the
  main cities are labelled by the page itself.

## API

`/api/health`, `/api/status` (`ok`, `at`, `stale_after_s`), `/api/towns`, `/api/areas`,
`/api/overview`, `/api/forecast?town=<id>`, `/api/shabbat?town=<id>`, `/api/sea`, `/api/radar`.

## Follow-up

No MCP tool yet: the public MCP server lives in a separate repository.
