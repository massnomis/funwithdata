# Hub — ziondata.link front page

The directory page for the ziondata.link projects. It holds no measurements
of its own: it lists the projects in `sites.json`, links to each one, and
shows each project's own status and data age. Standard library only, no
build step, no database.

## Files

| File | What it is |
|---|---|
| `index.html` | The page. Inline CSS and JavaScript; cards are rendered from the catalog. Works without JavaScript (a plain link list is in the page) and without this server (static hosting shows the sites with no live status). |
| `sites.json` | The public catalog: groups and one entry per listing. This file is public — a static host serves it as-is. |
| `serve.py` | Serves the page, the catalog, `/api/status`, `/api/health`, `/robots.txt`, `/llms.txt`, `/sitemap.xml` and the favicon, with security headers on every response. |
| `sites.private.example.json` | Shape of the owner-only catalog. The real `sites.private.json` is never committed and is only served to a request that presents the owner token. |
| `Dockerfile` | `python:3.12-slim` image; the private catalog is deliberately not copied in. |
| `tests/` | Catalog shape, status classification, privacy and header tests. No test calls a live site. |

## Run it

```sh
python3 apps/hub/serve.py            # http://127.0.0.1:8790
python3 apps/hub/serve.py --port 9000
```

Environment, all optional:

- `HUB_HOST`, `HUB_PORT` — bind address and port (default `127.0.0.1:8790`;
  the Docker image sets `0.0.0.0:8790`).
- `HUB_OWNER_TOKEN` — when set, a request presenting the same value
  (`?token=` in the page URL, or an `Authorization: Bearer` header) also
  sees `sites.private.json` entries. When unset, nobody does. The token is
  a credential: keep it out of the repo, out of chat, and treat an
  owner-view bookmark as a password. `?all=1` is not a credential and
  reveals nothing.

## Test it

```sh
python3 -m pytest apps/hub/tests -q
```

Tests use invented `*.example` hosts and a local server on an ephemeral
port. They never contact the live sites, so they are safe to run anywhere.

## Catalog schema (`sites.json`)

Top level: `{"groups": [...], "sites": [...]}`.

A group: `id` (lowercase, hyphens), `title`, `lead` (one plain sentence;
if it starts with a count word, the tests check it against the listings).

A site:

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | Short lowercase key. Status is keyed by it, so it must be unique. |
| `group` | yes | Must match a group `id`, or the card is dropped. |
| `emoji`, `name`, `desc` | yes | Card heading and one-or-two-sentence description. Say what the visitor gets, and which sibling to start with when two projects overlap. |
| `source` | strongly recommended | Plain-words source line shown on the card, e.g. which feed or records the numbers come from. Name the upstream source; do not claim a licence the project page does not claim. |
| `url` | yes | The project's page. Probed for status; linked from the card, the no-JavaScript list, `llms.txt` and the sitemap. |
| `data_url` | yes for public listings | The project's own status/freshness document (JSON). Fetched server-side for data age or health. No fragment — fragments never reach a server. Two listings may share one only when one is a view inside the other (the tests pin the allowed pairs). |
| `embed` | yes | `true` allows a click-to-load Preview iframe and adds the site's origin to the Content-Security-Policy `frame-src` list. Set `false` for anything behind a sign-in, and for a site whose own headers refuse framing (`Content-Security-Policy: frame-ancestors 'self'` or `X-Frame-Options: SAMEORIGIN`): a preview iframe there would only log a console error, so the card stays link-only. Bus Map is the approved exception (2026-12-31): bus2 sends `frame-ancestors 'self' https://ziondata.link` with no X-Frame-Options, so its card embeds. |
| `health_required` | no | `true` means a failed `data_url` check marks the card degraded, not merely age-unknown. Use it for canonical sites whose health document is part of their contract. |
| `planned` | no | `true` lists the project without probing it or offering a preview. |
| `private` | never in `sites.json` | Owner-only sites belong in `sites.private.json`. A `private: true` entry that lands in the public file is still withheld from the public catalog, status, sitemap, `llms.txt` and the CSP frame list — but move it, do not rely on that. |

Adding a listing also means: add its link to the no-JavaScript list in
`index.html`, update the counts in the page's trust strip and directory
line, check the group `lead`, place it in a topic in `index.html`
(unplaced listings fall under "Other projects"), and add a Hebrew
name/description/source to `HE_SITES` in `index.html` (without one the
card falls back to English in the Hebrew view). The tests fail when the
catalog, the counts and the no-JavaScript links disagree.

The first screen has static "Start here — pick a job" tiles linking the
canonical site per job; they are plain HTML in `index.html` (with Hebrew
labels in the page's string table) and must be updated by hand if a
canonical URL changes. The language toggle defaults to English;
`?lang=he` switches the page to Hebrew with `dir=rtl`. Nothing about
the choice is stored.

## Status semantics

`GET /api/status` answers immediately from the last completed check and
refreshes in the background (at most every 30 seconds, however many
visitors there are). A cold cache reports every site as `unknown` and the
page asks again in a few seconds. Public requests never contact
owner-only URLs.

Per site, `state` is one of:

- `up` — the page answered 2xx and its data is within its own limit.
- `stale` — answering, but the published data age is past that site's own
  refresh limit (weeks is normal for property releases).
- `degraded` — answering, but its health document says something is wrong
  (upstream not answering, feed stopped, or a `health_required` check
  failed). Degraded outranks stale.
- `redirect` / `sign-in` — answering with a redirect; `sign-in` when the
  redirect goes to an access login page. Neither is called "live".
- `down` — error status, or no answer at all.
- `planned` — listed, not probed. `unknown` — not checked yet.

Freshness fields: `data_age_s` / `data_at` when the project publishes an
age, `data_label` for a plain-words health label, `data_note` for detail,
and `data_stale_after_s` for the refresh limit the stale verdict used
(null when none is known — the page then never says "on schedule").
Top-level snapshot fields: `snapshot_age_s`, `snapshot_stale`,
`snapshot_refreshing`, `snapshot_ttl_s`. A failed refresh keeps the
last good snapshot, labelled stale, and backs off (30s doubling to a
300s cap) instead of re-probing on every request; transient network
errors and 5xx freshness documents get one bounded retry. Public
`/api/status` responses carry a short shared cache header
(`max-age=15, stale-while-revalidate=30`); the owner view is `no-store`.
`data_age_unknown: true` means no age could be confirmed — the page says
"Age unknown", never "Live" or "up to date". Responding is not the same
as current, and the page wording keeps that distinction everywhere.

If the status check itself fails in the browser, the page keeps the last
good status with a notice saying so; on a first-load failure it hides
statuses and says the links still work. If the catalog fails to load, the
page shows a plain "list didn't load" message with a retry button.

## Health and monitoring

`GET /api/health` is the hub's own liveness check, separate from the
per-site status above. It returns `200 {"ok": true, "sites": N,
"status_checked": <ISO time or null>}` when the catalog loads with at
least one public listing and the page file is readable, and
`503 {"ok": false, ...}` when it does not (for example a corrupt or
empty catalog). It never probes the listed sites, so it stays fast and
cannot be used to make the hub hammer them. `status_checked` is the time
of the last completed background status check, or `null` before the
first one finishes.

Point uptime monitoring at `/api/health` and alert on a non-200 or
`"ok": false`. Monitoring, alert delivery and subscriptions live outside
this repo (operations owns them); nothing here pages anyone by itself.
A green hub health check says the directory is serving — it does not say
every listed project is up. That is what `/api/status` and the page's
summary line are for.

## Security and privacy notes

- Every response from `serve.py` — page, JSON, redirect, 404 and
  framework error pages alike — carries the same security headers:
  an enforcing Content-Security-Policy, `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY` with `frame-ancestors 'none'`,
  `Referrer-Policy: strict-origin-when-cross-origin`, a restrictive
  `Permissions-Policy`, HSTS and `Cross-Origin-Opener-Policy: same-origin`.
- The CSP is built for this page: inline script and style are allowed
  (`'unsafe-inline'`) because the page is one file; `frame-src` lists
  exactly the origins of catalog sites with `embed: true`, so a Preview
  can only load a listed project; `connect-src 'self'` because the page
  only fetches its own catalog and status. One external script host is
  allowed for the analytics script the CDN edge injects; if that
  injection is ever switched off, remove the host from
  `content_security_policy()` in the same change.
- The page sets no cookies and keeps nothing between visits (no local or
  session storage). Status probing happens server-side, so visitors'
  browsers never contact the listed sites until they open or preview one.
- Static hosting note: the headers above come from `serve.py`. If the
  page is ever served by a static host instead, that host must set
  equivalent headers, and `/api/status` / `/api/health` will not exist —
  the page then shows the sites without live status, by design.

## Attribution

Each card's `source` line names where that project's numbers come from,
and each project's own page is the authority on its sources, caveats and
terms. Across the catalog those sources include the open-bus live feed
and the Ministry of Transport GTFS timetable, prices published by
Israel's food chains via the Open Israeli Supermarkets API, adsb.lol and
OpenSky Network aircraft data, adsbdb routes, the Israel Airports
Authority schedule and CBS files via data.gov.il, Israel Tax Authority
sale-deal records (nadlan.gov.il), and Survey of Israel / GovMap open
cadastral layers.

Cite the project you used and the source its page names. Reuse of links
and figures is welcome with attribution to ziondata.link, subject to each
upstream source's own terms — this hub grants no rights in upstream data
and claims no licence on any source's behalf. See `/llms.txt` for reuse
and polite-use notes.

## Deploy and rollback

The hub is one small service; deploy it on its own, without touching the
listed projects.

1. Land the change on the main branch through the usual review.
2. Update the checkout on the serving machine and restart only the hub
   service.
3. Verify: the front page loads, `/api/health` returns `"ok": true`,
   `/api/status` lists every public site, the summary line counts match
   the catalog, one Preview opens, and the response headers are present
   (for example `curl -sI https://ziondata.link/`).
4. Check the page at phone width before calling it done.

Rollback is the reverse: revert the commit (or restore the previous
`sites.json` for a catalog-only change), restart the hub service, and
repeat the verification. There is no database or stored state to unwind;
the status cache rebuilds itself within a minute.
