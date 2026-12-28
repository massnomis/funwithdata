# Bus race: merge, deploy and port checklist

For the race feature that spans three surfaces: bus2 web (`/api/race` + panel in
`apps/bus_map_prototype`, live from the private `bus-map-prototype` checkout),
Zion Transport Streamlit (`apps/buses/modes/race.py`, bus.ziondata.link/race)
and iOS Bus2 (`ios/Bus2`). Written 2026-12-28 against PR #216
(`feat/bus-race-20261228`, head `935726e`) plus the smart-race branches based on
it. Nothing here has been merged or deployed by writing it: run it only on
Samuel's say-so for the merge/deploy step itself.

Ground rules for every step: git hooks disabled
(`git -c core.hooksPath=/dev/null -c core.fsmonitor=false`), commit identity
`massnomis <23089346+massnomis@users.noreply.github.com>`, zero new spending,
no clinic/leahmass/sam-whatsapp/OpenClaw-main anything, batch each branch into
one push, and never restart a unit by hand when `ops/deploy.sh` can do it with
its health gate and rollback point.

## 0. Before merging anything

- [ ] `git fetch origin` in a clean checkout; note current `origin/main`
      (PR #216 was based on `21a0ccf`; main has since moved, e.g. #217).
- [ ] Confirm each smart branch is based on PR #216's head and list its files:
      `git diff --stat 935726e..<smart-branch>`. Streamlit lane must touch only
      `apps/buses/**` (+ this runbook); web lane only
      `apps/bus_map_prototype/**`; iOS lane only `ios/Bus2/**`. Any overlap
      between lanes is a stop-and-reconcile, not a merge-time surprise.
- [ ] Known pre-existing failure on the PR #216 base (also on main):
      `apps/buses/tests/test_menu_categories.py::test_supermarkets_has_no_more_bucket_and_keeps_every_page`
      expects the old supermarkets page list; `apps/supermarkets/app.py`
      SECTIONS now also has `popular`. Fix the expected list in whichever PR
      lands first, or record it as known-red with Samuel's agreement — do not
      deploy buses believing the suite is green when it is not.
- [ ] Tests per surface, in a fresh venv, no live outside APIs:
      - buses: `cd apps/buses && python -m pytest tests/test_race.py tests/test_menu_categories.py tests/test_trip_planner.py -q`
      - bus_map: `cd apps/bus_map_prototype && python -m pytest tests -q`
        (race, positions-latency and server suites included)
      - iOS: simulator build + Race unit tests + Maestro tap-through on the
        Mac (Xcode exception); no physical-phone install without Samuel.

## 1. Merge order (funwithdata)

1. [ ] Update PR #216 onto current main (merge main in or rebase), re-run the
       three test sets, then merge PR #216 with a **merge commit, not squash**:
       the smart branches are based on its head `935726e`, and a merge commit
       keeps that ancestry so they rebase cleanly. If it was squash-merged
       anyway, rebase each smart branch with
       `git rebase --onto origin/main 935726e <smart-branch>`.
2. [ ] Rebase each smart branch onto the new main, re-run its surface tests,
       push once per branch, open/refresh its PR, merge one at a time
       (Streamlit, web, iOS in any order — they touch disjoint files).
3. [ ] After the last merge, `origin/main` contains: `/api/race`, the web race
       panel, Streamlit smart race (live-adjusted judging, confidence,
       handicap, rematch, share, in-page alerts) and the iOS Race screen.

## 2. Deploy Zion Transport (Streamlit race)

```bash
cd ~/funwithdata   # WSL, clean, on main
ops/deploy.sh buses --dry-run
systemctl --user stop ziondata-health.timer   # watch this one closely; restart it after
ops/deploy.sh buses
systemctl --user start ziondata-health.timer
```

`buses` = unit `ziondata-buses`, port 8720, health
`http://127.0.0.1:8720/_stcore/health` and `https://bus.ziondata.link/_stcore/health`
(both exactly `ok`), restart verified by MainPID/ActiveEnterTimestamp change.
Remember the shared checkout: other units load this code at their next
restart, health-timer restarts included.

Verify (phone width 390×844, isolated profile, then Samuel's real phone):

- [ ] https://bus.ziondata.link/race loads; four pickers suggest stops.
- [ ] A race leaving **Now** judges **Live-adjusted** by default: banner,
      verdict line, per-racer confidence, basis per ride, freshness caption.
- [ ] **Leave at** a fixed future time judges **Scheduled** and says live
      delays are not included; the Judge-by control is disabled when the
      start is over 90 min away.
- [ ] Head start moves the verdict and is named in the banner; the fair-
      handicap suggestion appears when no head start is set.
- [ ] Rematch: Swap racers / Reverse both trips / Rematch now all re-run.
- [ ] Share link reopens the same stops, time and head start; an old
      pre-handicap link still opens.
- [ ] In-page alerts toggle says plainly there is no push; with it on and
      the tab open, a leave-by/lead-change toast appears once.
- [ ] Direction: map shows both route polylines with arrows pointing the way
      each bus travels, get-on/get-off rings and start/finish labels; each
      card names the terminus it is heading towards and its next stops in
      order; a live vehicle is marked with its heading. The shape caption
      matches reality: GTFS street shapes where the store has them, and a
      counted straight stop-to-stop fallback where it does not — never a
      straight line dressed as the street.
- [ ] Unit log clean: `journalctl --user -u ziondata-buses -n 50 --no-pager`
      (or `~/run-logs/`), no traceback on race load.

## 3. Port to the private bus-map repo and deploy bus2

Live bus2 does **not** run from funwithdata: unit `ziondata-busmap`, port
8795, checkout `~/bus-map-prototype` (private repo, flat layout). Port, do not
copy the folder over it — the private copy carries the SSE push (`/api/events`,
PR #18 there) and the area-latency fix that funwithdata may lag.

File mapping (funwithdata → private):

| funwithdata | private |
|---|---|
| `apps/bus_map_prototype/server.py` (race hunks only) | `server.py` |
| `apps/bus_map_prototype/public/index.html` (race panel hunks only) | `public/index.html` |
| `apps/bus_map_prototype/tests/test_race.py` | `tests/test_race.py` |
| `apps/bus_map_prototype/README.md` (race line) | `README.md` if present |

- [ ] In `~/bus-map-prototype`: clean tree, fetch, branch
      `feat/bus-race-port-20261228` from its `main`.
- [ ] Apply only the race hunks (`race_payload`/`race_response`/`/api/race`,
      panel, i18n strings, `close_call`). Confirm by diff that `/api/events`
      SSE, `/api/area` core-slicing and the positions cache are untouched.
- [ ] Private tests green, including its SSE events suite:
      `python -m pytest tests -q` in a fresh venv from its requirements.
- [ ] One batched push, PR in the private repo, merge to its `main`.
      (`ops/deploy.sh busmap` fast-forwards `~/bus-map-prototype` to its
      `origin/main`; an unmerged port branch will not deploy.)
- [ ] Deploy and verify:

```bash
cd ~/funwithdata
ops/deploy.sh busmap --dry-run
systemctl --user stop ziondata-health.timer
ops/deploy.sh busmap
systemctl --user start ziondata-health.timer
```

Verify:

- [ ] Health gate passed (local + https://bus2.ziondata.link title marker).
- [ ] `/api/race` with real stop ids (take them from `/api/stops?q=…` first):
      `curl -s 'https://bus2.ziondata.link/api/race?from1=<id>&to1=<id>&from2=<id>&to2=<id>'`
      returns `winner`, `margin_minutes`, `basis`, `close_call`, both racers'
      depart/arrive/lines, and the honest scheduled note. `from == to` is a
      clean 400, not a 500.
- [ ] SSE still pushes: `curl -N --max-time 20 https://bus2.ziondata.link/api/events`
      shows a `snapshot` event; the map still updates with polling as fallback
      (block EventSource in the isolated profile and confirm positions move).
- [ ] `/api/area` freshness unchanged (median ping age ~2 min in Tel Aviv,
      not the old ~15 min Stride lag).
- [ ] Phone width 390×844: race panel fits, four pickers work, winner banner
      and cards readable, share link `?race=from1,to1,from2,to2` restores
      and runs, EN and HE labels both render (RTL not broken).
- [ ] Samuel's real phone check before calling it done.

## 4. iOS Bus2

- [ ] Simulator: build, Race screen tap-through (pickers, winner banner,
      Scheduled/live label, accessibility labels), unit tests green.
- [ ] Physical install only with Samuel present (free personal team, 3 apps
      at once — a reinstall rotates something out) and his approval to
      release to his phone.
- [ ] Race screen against live bus2 `/api/race` after step 3, not before:
      the app has nothing to call until the port is deployed.

## 5. Rollback

- Buses: `ops/deploy.sh buses --rollback` (back to the recorded previous
  commit; running it again toggles forward). Same shape for busmap:
  `ops/deploy.sh busmap --rollback`. The script auto-rolls-back on a failed
  health gate; a leftover `~/.local/state/funwithdata-deploy/<site>.pending`
  marker means a deploy did not settle — check HEAD and the unit, then remove
  the marker; never delete it blind.
- Code: revert the merge commits on funwithdata main (and the port merge in
  the private repo), then deploy the affected site again. Reverting PR #216
  alone after the smart branches landed will conflict — revert newest first.
- iOS: previous build stays on the phone until a reinstall replaces it;
  there is no server-side rollback for the app.
- After any rollback, re-check the verify lists above for the surface rolled
  back, and confirm `ziondata-health.timer` is running again.

## Stop conditions

Dirty or diverged live checkout, a smart branch touching another lane's
files, the private port diff touching SSE/area code, a health gate that only
passes on the old process, or any step needing money, a new dependency, a
public API change beyond `/api/race` as merged, or DNS/Cloudflare changes:
stop and ask Samuel. Those were never part of this feature.
