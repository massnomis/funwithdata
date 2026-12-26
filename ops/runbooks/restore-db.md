# Runbook: restore a database from backup

Daily local backups are written by `ops/ziondata-backup.sh` (timer:
`ziondata-backup.timer`) to `/mnt/d/ziondata-backups/daily/`:

- `ziondata-core-YYYYMMDD-HHMMSS.dump` (+ `.sha256`) — Postgres, custom format
- `nadlan-YYYYMMDD-HHMMSS.sqlite` (+ `.sha256`) — nadlan SQLite database

This is a same-PC backup: it protects against a bad deploy, a corrupt
file, or an accidental delete — not against losing the PC. Restoring
overwrites current data, so work slowly and keep the current copy.

## 0. Before touching anything

```bash
ls -lt /mnt/d/ziondata-backups/daily/ | head
tail -n 5 ~/run-logs/ziondata-backup.log     # when did the last good backup run?
```

Pick the newest backup from **before** the problem started. Verify it:

```bash
cd /mnt/d/ziondata-backups/daily
sha256sum -c nadlan-YYYYMMDD-HHMMSS.sqlite.sha256
sha256sum -c ziondata-core-YYYYMMDD-HHMMSS.dump.sha256
```

If a checksum fails, do not restore that file; try the previous set.

## 1. Restore the nadlan SQLite database

```bash
# Stop only the nadlan unit so nothing writes during the swap.
systemctl --user stop nadlan

# Keep the current database, whatever state it is in.
cp -a ~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite \
      ~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite.before-restore-$(date +%Y%m%d-%H%M%S)

# Put the backup in place (copy, never move: the backup set stays intact).
cp -a /mnt/d/ziondata-backups/daily/nadlan-YYYYMMDD-HHMMSS.sqlite \
      ~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite
rm -f ~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite-wal \
      ~/funwithdata/apps/nadlan_prices/data/nadlan.sqlite-shm

# Integrity-check the restored file before starting the site.
python3 - <<'PY'
import sqlite3
from pathlib import Path
path = Path.home() / "funwithdata/apps/nadlan_prices/data/nadlan.sqlite"
con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
print(con.execute("PRAGMA integrity_check").fetchone()[0])
con.close()
PY

systemctl --user start nadlan
sleep 5
curl -fsS http://127.0.0.1:8760/_stcore/health
curl -fsS https://nadlan.ziondata.link/_stcore/health
```

Expect `ok` from the integrity check. If it prints anything else, stop,
put the `.before-restore-*` copy back, and try an older backup.

## 2. Restore the ziondata-core Postgres database

The database runs in Docker (compose project `ziondata-core`, service
`db`). Credentials live in that container's own environment — use them
inside the container, never print them or put them on a command line.

```bash
# Find the db container.
cid="$(docker ps -q --filter label=com.docker.compose.project=ziondata-core \
                     --filter label=com.docker.compose.service=db | head -n 1)"
echo "$cid"

# Confirm the dump is listable before restoring anything.
docker exec -i "$cid" pg_restore --list \
  < /mnt/d/ziondata-backups/daily/ziondata-core-YYYYMMDD-HHMMSS.dump > /dev/null \
  && echo "dump is readable"
```

Take a fresh dump of the current (broken) state first, so the restore is
reversible, then restore. Stop the app/collector containers that write to
the database while restoring; leave `db` running. The exact container
names are in the compose project — list them, stop only the writers:

```bash
docker ps --filter label=com.docker.compose.project=ziondata-core \
          --format '{{.Names}}  {{.Label "com.docker.compose.service"}}'
# docker stop <api-and-collector-container-names>

docker exec "$cid" sh -c 'exec pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  > /mnt/d/ziondata-backups/daily/ziondata-core-before-restore-$(date +%Y%m%d-%H%M%S).dump

docker exec -i "$cid" sh -c \
  'exec pg_restore --clean --if-exists --no-owner -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  < /mnt/d/ziondata-backups/daily/ziondata-core-YYYYMMDD-HHMMSS.dump
```

`pg_restore --clean` drops existing objects before recreating them; some
"does not exist" notices are normal with `--if-exists`, real errors are
not — read the output. Then restart the writer containers you stopped and
check the sites that depend on the core data, locally and publicly
([README.md](README.md) table).

## 3. After any restore

- Open the affected public site(s) and confirm the data looks right and
  its freshness timestamp makes sense for the backup's age.
- Run one backup by hand to prove the backup path still works:
  `~/funwithdata/ops/ziondata-backup.sh` and check
  `tail ~/run-logs/ziondata-backup.log`.
- Keep the `.before-restore-*` copy until you are sure the restore is
  good, then delete it deliberately.
- If the restore was needed because of a bad deploy, roll the code back
  too ([site-down.md](site-down.md) step 4) so code and data match.
