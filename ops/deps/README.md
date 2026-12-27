# Weekly dependency audit

Why: the 2026-12-26 dependency audit found MapLibre GL 4.7.1 — two major
versions behind, with a CVSS-10 XSS advisory (CVE-2026-85061) — loading from
a CDN with no integrity hash on nadlan and the bus map. Nothing had flagged
it because CDN libraries are invisible to `pip-audit`, `npm audit` and
Dependabot: they exist only as URLs in HTML. This folder closes that blind
spot and watches everything else weekly. Approved by Samuel 2026-12-26.

## The three layers

| Layer | What it does | Where |
|---|---|---|
| Dependabot | Weekly PRs proposing updates: pip (every app directory), npm (supermarket2 web + the CDN tracking manifest), GitHub Actions. Minor/patch grouped into one PR per directory; majors arrive alone and need a decision. | `.github/dependabot.yml` |
| Audit workflow | Mondays: `pip-audit` over **every** `requirements*.txt` (Dependabot only reads `requirements.txt`, so dev/build files are covered here), `npm audit`, and the CDN drift check. A red run emails the repo owner. | `.github/workflows/deps-audit.yml` |
| CDN manifest | The exact CDN libraries, versions and SRI hashes the HTML must carry, mirrored as exact pins in `cdn/package.json` (+ lockfile) so Dependabot/`npm audit` can see them. Nothing is installed or served from `cdn/`. | `ops/deps/cdn-manifest.json`, `ops/deps/cdn/` |

`audit_deps.py` runs all three checks locally too (stdlib only):

```bash
python3 ops/deps/audit_deps.py             # everything (needs pip-audit + npm)
python3 ops/deps/audit_deps.py --cdn-only  # offline drift check, no tools needed
python3 -m pytest ops/deps/tests -q        # tests for the drift check
```

Exit codes: `0` clean, `1` findings, `2` a check could not run (tool
missing or registry blocked — reported as an error, never as clean).

## When Dependabot opens a PR

- **pip / npm minor-patch group**: read the release notes linked in the PR,
  run the app's tests, merge. These are the routine weekly ones.
- **Major version** (own PR): a decision, not a chore. Check what breaks,
  especially Streamlit/FastAPI/React majors.
- **`deps(cdn)` PR** (tracking manifest): the site itself still loads the old
  version from the CDN. To take the update: change the URL in the HTML, add
  the new SRI hash (`openssl dgst -sha384 -binary file.js | openssl base64 -A`,
  prefixed `sha384-`), update `cdn-manifest.json`, then merge the Dependabot
  PR (or bump `cdn/package.json` and regenerate its lockfile with
  `npm install --package-lock-only --ignore-scripts` in `ops/deps/cdn`).
  The drift check fails until HTML, manifest and pins agree again — that is
  the point. Visually check the map/page at phone width before merging.
- Never merge a `deps(cdn)` PR alone without updating the HTML: the drift
  check will (correctly) go red, because the manifest would claim a version
  the site does not load.

## Known findings this will keep reporting until fixed

- **MapLibre 4.7.1** (nadlan2 and the live bus map in the private
  `massnomis/bus-map-prototype` repo — verified 2026-12-26): CVE-2026-85061,
  no SRI. Fix is the upgrade to a patched 5.x/6.x + SRI, a separate PR with a
  rendered-map check. `npm audit` on `ops/deps/cdn` will flag it weekly
  until then; that noise is intentional.
- **pillow 13.0.0** CVE-2026-137940, transitive via Streamlit, no fixed
  version published at audit time, no direct PIL use in the repo.
  `pip-audit` will flag it until a fix ships.
- **Leaflet 1.9.4** CVE-2025-69993: false positive as used (all popup HTML
  goes through `esc()`); see the note in `cdn-manifest.json`.

## PC timer alternative (not installed — ask first)

If GitHub Actions is unavailable or Samuel prefers the PC to own this, the
same script can run weekly on the PC like the other `ziondata-*` timers.
Templates are in `ops/systemd/ziondata-deps-audit.{service,timer}`
(Mondays ~09:20 Israel time, logs to `~/run-logs/ziondata-deps-audit.log`,
non-zero exit on findings). **They are not installed or enabled by this
change** — enabling a new timer/service needs Samuel's explicit go-ahead.
When approved, on the PC:

```bash
cp ~/funwithdata/ops/systemd/ziondata-deps-audit.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ziondata-deps-audit.timer
```

The PC also needs `pip-audit` available (`pip install pip-audit==2.10.1`
into the shared venv or a small dedicated one) and Node/npm for the npm
check; without them the script exits `2` and says which check did not run.

## The live bus map repo

`massnomis/bus-map-prototype` is the live bus2 code and has the same shape:
pinned `requirements.txt` at the root and MapLibre 4.7.1 from unpkg with no
SRI in `public/index.html`. It gets the same treatment in its own PR
(Dependabot for pip + a CDN tracking manifest + the audit workflow), so the
live site is watched too, not just this repo's copy.

## One manual step: activating the audit workflow

The GitHub App Muse pushes through does not have the `workflows`
permission, so pushing `.github/workflows/deps-audit.yml` is rejected with
403. The workflow file therefore ships in this PR as
`ops/deps/deps-audit.workflow.yml`. To activate it, Samuel (repo owner)
does one of:

1. **Web UI (1 minute):** open the repo on GitHub → Add file → Create new
   file → name it `.github/workflows/deps-audit.yml` → paste the contents
   of `ops/deps/deps-audit.workflow.yml` → commit to `main`. Then delete
   `ops/deps/deps-audit.workflow.yml` in the same or a follow-up commit.
   Or, in the web editor, rename/move the file to that path.
2. **Grant the permission:** GitHub → Settings → Applications → the Muse
   GitHub App → grant "Workflows" write permission for this repo. After
   that, Muse can push the file to `.github/workflows/` directly.

Until then Dependabot still runs weekly (it needs no workflow file), and
`audit_deps.py` can be run by hand or via the PC timer below. The same
applies to `massnomis/bus-map-prototype`.
