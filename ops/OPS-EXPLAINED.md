# Ops explained — health exit codes, failed ledger rows, staleness thresholds

Written 2026-12-29 from the funwithdata and ziondata-core code as of
that date. File:line citations are to that state; re-check after the
next deploy lands.

## 1. Health-check exit codes — why "exit 1" can sit next to "success"

There are two different health paths; they answer different questions.

**Process health** (`ops/health_check.py`, Mac/host hourly checker):
exit `0` = every local + public check passed; exit `1` = at least one
site failed local or public probe after one retry
(`health_check.py:270,282` — `return 1 if failures else 0`). Alerts fire
only on change (down/recovery), repeat every `HEALTH_REPEAT_HOURS`
(default 6) while down (`health_check.py:50`).

**Data freshness** (`ops/data_freshness.py`, run every 3 min by
`ziondata-health.timer` after the process checks): exit `0` = no site
stale/degraded; exit `1` = at least one site's *data* is stale or
degraded (`data_freshness.py:214,229`). It never restarts anything —
restarting a site does not fix an upstream feed
(`data_freshness.py:19-20`). A site whose freshness document does not
answer, or has no timestamp, is `unknown`: logged every run, not
alerted, and never read as fresh (`data_freshness.py:22-24,114-124`).
Stale/degraded alerts once, repeats every `FRESHNESS_REPEAT_HOURS`
(default 6), recovery alerts once (`data_freshness.py:11-17,132-156`).

**Why systemd shows success anyway:** every `ExecStart` in
`ops/systemd/ziondata-health.service` is prefixed with `-`
(e.g. line 30 `ExecStart=-/usr/bin/python3 …/data_freshness.py`), which
tells systemd to ignore that command's exit status so one failing check
does not stop the remaining checks in the oneshot. So the unit result
is `success` / exec_status `0` even on a run where freshness exited 1
because planes data was stale. That is by design, not a contradiction:
the exit code is a signal for scripts/log readers; the alert route is
`~/run-logs/alerts.log` + optional `alert-hook.sh` (ntfy), and the
per-run summary line is in `~/run-logs/ziondata-freshness.log`.
Reading guide: unit failed = the checker itself broke; exit 1 in the
freshness log + an ALERT line = data stale, process fine; `unknown`
repeated = freshness document broken, investigate the site, data age
is not proven either way.

Contrast: `ziondata-r2-backup.service` has no `-` prefix on its failing
path, so its exit 2 (gate closed) shows as a genuinely failed unit —
the only failed unit on 2026-12-29 08:42 IST (REPORT task 1/7).

## 2. Failed job-ledger (`runs`) records — what they mean

Every owner job records every run in core Postgres `runs`
(`job_name`, `source`, `trigger`, `status`, `heartbeat_at`, `detail`;
DATA-OWNERS rule 4). Statuses are `success | partial | failed`
(`ops/run_record.py:26`). A `failed` row means that one run of that job
did not publish: the previous good data stays served, and the route's
meta envelope degrades (`status`/`reason`) instead of freezing the last
good answer as current (DO rules 3+7). It does **not** mean data was
lost or that the site is down. `partial` means published with reduced
coverage (e.g. world metadata-only, some chains missing). Ops jobs
(backup, backup-drill, migrate) write best-effort rows: a failed audit
row warns in the log but never fails a good backup (DO rule 4).

How to summarise failures (the shape a report should take, instead of a
bare count like "58 failed"): group by `job_name` + `detail` reason
over a window, show last success per job beside it, and separate
expected failures (gate closed, upstream timeout with fallback served,
quota pacing) from unexpected ones (schema/gate validation, auth).
"When did it last succeed" is one query per job (DO rule 4); bus and
aircraft rows prune after 7 days, health-collector rows likewise, so
failure history older than that is gone by design — summarise weekly
if a trend is wanted. A job with failed rows but a recent success and
fresh meta is healthy-with-noise; a job whose last success is older
than its staleness threshold below is the real incident.

## 3. Per-site staleness thresholds (one set, shared hub + checker)

Thresholds live in the hub's `interpret_data`
(`apps/hub/serve.py:64`) and are loaded by path into
`ops/data_freshness.py:77-83` so visitors and alerts judge identically.
Sites publish `stale_after_s` in their freshness document; the hub
defaults to 900s when absent (`serve.py:161-164`). Age is judged on the
data timestamp, not fetch time; missing/unreadable timestamp =
age unknown, never fresh (`serve.py:70-76,173-181`).

| Site / surface | Stale after | Judged on | Citation |
|---|---|---|---|
| buses (Zion Transport) | 10 min | newest bus report in freshness doc | `apps/buses/ui_components.py:634` publish(…, 10*60); docstring `data_freshness.py:7` |
| busmap (Bus Map) | feed flags; median ping >600s = stale | `feed_stopped`/`feed_late` cross-checked vs newest+median ping (≤600s clears a frozen flag) | `apps/hub/serve.py:78-126` |
| planes (Sky over Israel) | 90s | `fetched_at` + feed state delayed/down forces stale | `apps/hub/serve.py:141-149` |
| flights (Sky Radar) | 20 min | OpenSky snapshot time in freshness doc | `apps/flight_radar/app.py:62-66,1109-1113` publish(…, 20*60) |
| supermarkets (Explorer) | 36h | median chain-feed time | `apps/supermarkets/data.py:871,885` publish(…, 36*3600) |
| supermarket2 (Basket Map) | 36h | newest chain file received; pipeline status ≠ healthy = degraded | `apps/hub/serve.py:127-136` |
| nadlan (Property Prices) | 30 days | price-crawl `last_fetched` | `apps/nadlan_prices/app.py:353-357` publish(…, 30*24*3600) |
| nadlan2 + hotstreets | 30 days | static build `archive_retrieved` (deals-through shown) | `apps/hub/serve.py:137-140` |
| mappingaliya | 120 days | localities file build time | `apps/mapping_aliyah/app.py:141-148` publish(…, 120*24*3600) |
| govmap | 900s (15 min); `ok=false` = degraded immediately | status doc timestamp + upstream-ok flag | `apps/govmap/server.py:51` STATUS_STALE_AFTER_S=900; `serve.py:154-160` |
| hub default (any site, no `stale_after_s`) | 900s | doc `at` timestamp | `apps/hub/serve.py:161-164` |

Core client-side stale lines (apps reading `/v1`, last-good cache
downgrade): default 3600s; `/v1/status` 600s; `/v1/osm/geojson/` and
`/v1/towns` 35d (weekly import); `/v1/supermarkets/` 72h; `/v1/sites`
30d (`shared/ziondata_client.py:71-79`). Shared adapters: bus positions
300s (`shared/buses.py:111`), aircraft world 1800s = 15m cadence + one
missed cycle (`shared/aircraft.py:114`), store directory 6h / prices
4h (`shared/stores.py:101-102`).

Known honesty gap this table exposes: a site can be process-healthy
(200) while data-stale (planes, 3.3d at 2026-12-29 08:42) — that is
exactly what the freshness exit-1 + alert path exists to surface, and
why hub chips must show age, not just up/down.
