# Running nadlan

## On the PC (WSL Ubuntu, systemd): what is live since 23 December 2026

| Unit | What it does | Log |
|---|---|---|
| `nadlan.service` | the app on 127.0.0.1:8760; comes back by itself 5 s after it stops | `~/run-logs/nadlan.log` |
| `nadlan-health.timer` | every 3 minutes: restarts the app after 3 failed checks in a row | `~/run-logs/nadlan-health.log` |
| `nadlan-refresh.timer` | daily at 05:15 Israel time: `refresh_deals.sh`, 180 days back; a missed run happens at the next start | `~/run-logs/nadlan-refresh.log` |

Install, or update after editing a unit (user units, no root):

```bash
mkdir -p ~/.config/systemd/user
cp ~/funwithdata/apps/nadlan_prices/ops/systemd/nadlan* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now nadlan.service nadlan-health.timer nadlan-refresh.timer
loginctl enable-linger "$USER"   # keeps user units running with nobody signed in to Linux
```

```bash
systemctl --user status nadlan                 # is it running?
systemctl --user restart nadlan                # after updating the code
systemctl --user list-timers 'nadlan*'         # last and next runs
systemctl --user start nadlan-refresh          # refresh now
systemctl --user stop nadlan                   # stop it; the health check leaves it stopped
```

After a Windows restart, the scheduled task "WSL keep-alive Ubuntu-24.04" starts Linux at sign-in, and
these units start with it. The other sites and the tunnel have their own units: see `ops/README.md`.

Health and freshness, for monitors: `/health` (or `/healthz`) answers JSON
`{"status": "ok", "data_at": ..., "data_stale": ...}` — process up plus the
published price-crawl time and whether it is past its stale window;
`/_stcore/health` answers plain `ok` when the process serves. Unknown
addresses answer 404, not the app shell, so a monitor cannot be fooled by a
typo. The page also carries a Content-Security-Policy (`health_csp.py`;
Streamlit's front end still needs inline script/style, everything else is pinned to
this origin, Google Fonts and the basemap tiles). Both need the app started
through `serve.py`, as the unit does. `/app/static/freshness.json` carries the price-crawl time,
the newest deal date and how old the data may get before it counts as stale
(`at: null` means no data collected yet). Visitors never see tracebacks
(`.streamlit/config.toml`: `showErrorDetails = "none"`; details stay in
`~/run-logs/nadlan.log`), and uploads are capped at 2 MB — the only uploads
are the small watchlist/workspace JSON lists.

# Daily deals refresh (macOS launchd)

`refresh_deals.sh` runs `over_deals.py --recent 90` once a day. It re-fetches the last 90 days
from over.org.il and replaces those dates in `data/nadlan.sqlite`, because the Tax Authority
publishes deals weeks after they are signed. If the job missed days (Mac off), it also fills the
gap from the end of the last stored window. A week whose re-fetch comes back with fewer than 90%
of the stored rows is left as it was and the log says so. About 13 weekly windows, a few minutes.

The app needs no restart: its deal caches expire within an hour.

## Install on the Mac (once)

```bash
cp ~/funwithdata-nadlan/nadlan_prices/ops/com.funwithdata.nadlan-refresh.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/501 ~/Library/LaunchAgents/com.funwithdata.nadlan-refresh.plist
launchctl kickstart gui/501/com.funwithdata.nadlan-refresh     # one run now, to check it
tail -f ~/Library/Logs/funwithdata-nadlan-refresh.log
```

## Operate

- Log: `~/Library/Logs/funwithdata-nadlan-refresh.log` (each run ends with `ok` or `FAILED`,
  and the line before it gives the change, the total and the newest deal date).
- Status: `launchctl print gui/501/com.funwithdata.nadlan-refresh | grep -E "state|last exit"`.
- Run by hand: `ops/refresh_deals.sh` (or `DAYS=180 ops/refresh_deals.sh` for a longer look-back).
- After editing the plist: `launchctl bootout gui/501/com.funwithdata.nadlan-refresh`, then
  `bootstrap` again as above.
- Remove: `launchctl bootout gui/501/com.funwithdata.nadlan-refresh` and delete the plist.
