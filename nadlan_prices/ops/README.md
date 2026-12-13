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
