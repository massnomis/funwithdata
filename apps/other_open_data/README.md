# other.ziondata.link — Israel open-data playground

> **Status: canonical** — other.ziondata.link. See `REGISTRY.md`.

Streamlit showroom running the live resources from
[Israel-Open-Data-Resources](https://github.com/danielrosehill/Israel-Open-Data-Resources)
side by side, one tab per resource, so winners can be ported into the main
ziondata sites. Commissioned 2026-12-28.

- Live tabs: data.gov.il CKAN, Airport Authority flydata, Arnona rates,
  CBS price indices + series catalogue, Bank of Israel FX/SDMX, IMS weather,
  Knesset OData, Open Budget SQL, Open Bus Stride + GTFS listing,
  Pikud HaOref alerts (safety-framed), Tel Aviv GIS layers,
  Jerusalem/odata CKANs, iplan probe.
- Catalogue tab: all ~144 indexed projects with honest status; gated/dead/
  licence-unclear entries are link-outs, never faked data.
- Every tab: source + licence + fetched-at, CSV download, and a
  Love it / Maybe / Skip verdict. Verdicts tab exports JSON/CSV (session only).
- No scraping of terms-prohibiting sites, no personal data, no secrets.
- Runs on the PC (WSL) as `ziondata-other.service`, loopback port 8810,
  shared funwithdata venv, behind the ziondata Cloudflare tunnel.

## Operate

- Unit `ziondata-other.service` (`ops/systemd/`), loopback 8810,
  shared funwithdata venv, behind the ziondata Cloudflare tunnel.
  Logs: `~/run-logs/other.log` on the PC.
- Health: `http://127.0.0.1:8810/_stcore/health` and
  `https://other.ziondata.link/_stcore/health` answer exactly `ok`.
  Registered in `ops/health_check.py` (local + public probes) and
  deployable/rollback-able with `ops/deploy.sh other`.
- Tests (no network): `python -m pytest apps/other_open_data/tests
  ops/tests/test_health_check.py` from the repo root.
- Privacy/security: verdicts live only in the visitor's Streamlit
  session (exported by the visitor; nothing stored server-side),
  `gatherUsageStats = false`, no secrets or personal data. Server-side
  fetches are https-only to an allowlisted set of named public source
  hosts with an 8 MiB cap (`ALLOWED_FETCH_HOSTS` in `app.py`); adding
  a live tab on a new host means adding its host there, deliberately.
  Downloaded CSVs are formula-injection-neutralised.
