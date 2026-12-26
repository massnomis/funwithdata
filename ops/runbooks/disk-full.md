# Runbook: disk full

Symptoms: sites error on writes, deploys fail at `git fetch`, backups fail,
WSL or Docker containers stop. Free space first, investigate second — but
delete only things you can name. Never delete a database, a backup set, or
a Docker volume to make room.

## 1. Where is the space going?

In WSL:

```bash
df -h ~ /mnt/d 2>/dev/null
du -sh ~/funwithdata ~/bus-map-prototype ~/run-logs ~/.cache 2>/dev/null
du -sh ~/funwithdata/apps/*/cache ~/funwithdata/apps/*/data 2>/dev/null | sort -h
journalctl --user --disk-usage
docker system df 2>/dev/null
```

Also check Windows: the WSL virtual disk (`ext4.vhdx`) grows but does not
shrink by itself, so free space inside WSL is not the same as free space
on the Windows drive. Check the Windows drive in Explorer too.

## 2. Safe things to clear

```bash
# Old run logs (keep the recent ones; the health/backup logs are small)
find ~/run-logs -maxdepth 1 -type f -name '*.log' -mtime +30 -print
# review the list, then delete exactly those:
find ~/run-logs -maxdepth 1 -type f -name '*.log' -mtime +30 -delete

# Python caches and package caches
find ~/funwithdata ~/bus-map-prototype -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
pip cache purge 2>/dev/null || true

# systemd journal (user) — cap it rather than wiping it
journalctl --user --vacuum-time=14d

# Docker: inspect only. Do NOT run a blanket Docker prune here — it can
# delete the OSRM image and stopped containers the sites need in order
# to come back, which turns a disk problem into a rebuild. List what is
# there and remove a specific image only if you can name it as unused
# (never a volume):
docker system df
docker images
docker ps -a
# docker rmi <one-image-you-have-identified-as-unused>
```

App caches under `apps/*/cache` can usually be regenerated, but check the
app's README first: some caches hold the only copy of collected data, and
deleting one can mean hours of re-collection or a site with no data until
the next feed run. Prefer trimming by age inside the app's own retention
settings where they exist.

Backups: `ops/ziondata-backup.sh` already keeps a bounded retention
window on `/mnt/d/ziondata-backups/daily`. If that drive is the full one,
shorten retention deliberately or move older sets to another disk — do
not delete the newest set, and verify the newest set's `.sha256` files
still check out after any move.

## 3. If WSL itself is the problem

- If the Windows drive is full but WSL reports free space, compact the
  WSL disk from Windows (shut WSL down first; sites will be down during
  this, so pick a quiet moment and warn anyone who relies on them):

  ```powershell
  wsl --shutdown
  # then optimise the distro's ext4.vhdx with Optimize-VHD (Hyper-V tools)
  # or diskpart, following Microsoft's current WSL disk-space guidance.
  ```

- Long term: move bulk data (backups, large caches) to a second drive
  rather than growing the WSL disk, and keep at least ~10% of each drive
  free so databases and Docker keep working.

## 4. After freeing space

```bash
systemctl --user list-units 'ziondata-*' 'nadlan*' --no-pager --state=failed
tail -n 20 ~/run-logs/alerts.log
```

Restart only units that actually failed ([site-down.md](site-down.md)),
confirm one public page per affected site, and check the next backup run
succeeds (`tail ~/run-logs/ziondata-backup.log`).
