# nadlan2_service — dormant, not deployed

> **Status: dormant/optional** — not deployed. Do not delete. See `REGISTRY.md`.
> This optional FastAPI service is kept for the parcel, comparable-sales
> (comps) and saved-search features it implements. It is not part of the
> live nadlan2 site today, and nothing in production calls it.

Why it counts as not deployed (checked 27 December 2026):

- The live `ziondata-nadlan2` systemd unit on the PC serves only the static
  files in `apps/nadlan2/` (`python3 -m http.server 8785`). There is no
  systemd unit, tunnel route or other deployment for this service (it would
  listen on port 8780).
- The site is not wired to it: `window.NADLAN_API` in
  `apps/nadlan2/assets/config.js` is empty (`""`), so the saved-search /
  live parcel-history page stays off. The parcel and comps pages that are
  live read the static JSON files built by `apps/nadlan2/tools/`, not this
  API.
- The site works without it, by design.

What is kept here, for when it is wanted:

- `GET /v1/parcels/{code}/{gush}/{helka}` — sales recorded on one parcel.
- `GET /v1/comps` — comparable sales.
- `GET /v1/search`, `GET /v1/search/addresses` — place and address search.
- `POST /v1/saved`, `GET /v1/saved/{token}`,
  `GET /v1/saved/{token}/changes` — saved searches that report new sales
  (needs Redis; the random token in the link is the only key).
- `GET /v1/health`, and interactive docs at `/docs` when it is running.

Run and test instructions, settings (`NADLAN_DB`, `NADLAN_PRICES`,
`NADLAN_REDIS_URL`, `NADLAN_CORS_ORIGINS`, `NADLAN_SAVED_DAYS`, …) and how
to connect the site are in
[`../nadlan2/README.md`](../nadlan2/README.md#service-optional).
Tests: `cd apps/nadlan2_service && python3.11 -m pytest -q`.

Deploying it (a unit on the PC, a tunnel route, setting `NADLAN_API`, and
running Redis for saved searches) is a separate decision — ask Samuel
first. Until then, keep its dependencies pinned and its tests passing so
it stays revivable; Dependabot still watches `requirements.txt` here.
